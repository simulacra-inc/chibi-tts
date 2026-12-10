"""Training on annotated clips: a new model, a run continued, or a run started from another run's state with voices
added after its own (add-voice).

    chibi-tts train --train data/x/annotations/train.jsonl --validation data/x/annotations/validation.jsonl \
        --output runs/x --voices a,b --identity identity.json

    chibi-tts checkpoint runs/x/last.pt runs/x/model

The recipe is the published model's (``RECIPE``). Durations come from the annotations; the discriminators and the
auxiliary mel head are used in training only. Every save writes last.pt, the whole state of the run; Ctrl-C saves, and
``--resume runs/x/last.pt`` continues the run exactly. ``chibi-tts checkpoint`` writes the checkpoint folder of a state
with the identity of its run: ``identity.json`` holds the name, version, license and data, and a run started from
another takes the other's unless one is given.
"""
import argparse
from collections import defaultdict
import dataclasses
import json
import math
import os
from pathlib import Path
import signal
import sys
import threading
import time

import torch

from . import config as checkpoint
from .config import Config, source
from .data import AnnotatedDataset, BucketSampler, collate, split_batch
from .losses import WEIGHTS, Discriminators, TrainingSystem, accumulate_step, optimize_step
from .model import ChibiTTS
from .text import annotation_identity

TRAINING_FORMAT = 1
IDENTITY_KEYS = ("name", "version", "license", "data")
# The recipe of the published model (run main-l1 and the run it started from). micro_batch_frames splits each batch
# into parts of at most that many padded frames whose gradients are summed (losses.accumulate_step), for memory.
RECIPE = {"batch_frames": 9000, "max_batch": 32, "learning_rate": 3e-4, "warmup": 1000, "lr_half_life": 100000, "grad_clip": 10.0,
          "gan_start": 8000, "gan_ratio": 0.7, "gan_ramp": 3000, "feature_matching": 30.0, "gan_scale_max": 2000.0,
          "crop_samples": 8192, "crops": 2, "teacher_hold": 3000, "teacher_ramp": 7000, "teacher_final": 0.0, "validation_size": 32,
          "seed": 20261113, "weights": WEIGHTS, "micro_batch_frames": None}
SAVE_EVERY, LOG_EVERY = 1000, 10


def atomic_save(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def read_state(path, device="cpu"):
    """A training state (last.pt) of this repository's form."""
    state = torch.load(path, map_location=device, weights_only=True)
    if state.get("format") != TRAINING_FORMAT:
        raise ValueError(f"{path} is not a training state of format {TRAINING_FORMAT}")
    if state.get("input") != annotation_identity():
        raise ValueError(f"{path} was trained on tokens of another layout: {state.get('input')}")
    return state


def model_from_state(path, device="cpu"):
    """The model of a training state, with its step."""
    state = read_state(path)
    model = ChibiTTS(Config.from_dict(state["config"]))
    model.load_state_dict({k.removeprefix("model."): v for k, v in state["system"].items() if k.startswith("model.")})
    model.step = state["step"]
    return model.to(device).eval()


def read_json(path, keys):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not set(value) <= set(keys):
        raise ValueError(f"{path} may give {', '.join(keys)} only")
    return value


def read_identity(path):
    identity = read_json(path, IDENTITY_KEYS)
    if set(identity) != set(IDENTITY_KEYS):
        raise ValueError(f"{path} gives {', '.join(IDENTITY_KEYS)}")
    return identity


def save_checkpoint(folder, model, identity, step):
    checkpoint.save(folder, model, {**identity, "source": source()}, step)


def added_voices(old, new):
    """The voices ``new`` appends to ``old`` (two Configs), or None when they differ otherwise. Phase noise is a
    synthesis setting and may differ."""
    known = len(old.voices)
    if new.voices[:known] != old.voices or dataclasses.replace(old, voices=new.voices, phase_noise=new.phase_noise) != new:
        return None
    return list(new.voices[known:])


def load_with_new_voices(system, weights, known):
    """``weights`` of a system with the first ``known`` voices; voices after them start from the mean of those."""
    current = system.state_dict()
    tables = ("model.voices.weight", "model.frame_voices.weight")
    if set(weights) != set(current) or any(weights[k].shape != current[k].shape for k in current if k not in tables):
        raise ValueError("the state's weights are not those of this model")
    for name in tables:
        current[name] = torch.cat((weights[name], weights[name].mean(0, keepdim=True).expand(len(current[name]) - known, -1)))
    system.load_state_dict({**weights, **{name: current[name] for name in tables}})


def balanced_indices(dataset, limit):
    """Stable round-robin over voices, independent of manifest order."""
    groups = defaultdict(list)
    for i, row in enumerate(dataset.rows):
        groups[row["speaker"]].append(i)
    limit = min(max(limit, len(groups)), len(dataset.rows))
    selected = []
    for offset in range(limit):
        for voice in sorted(groups):
            if offset < len(groups[voice]):
                selected.append(groups[voice][offset])
                if len(selected) == limit:
                    return selected
    return selected


def check_leakage(train, validation):
    ids = {r["id"] for r in train.rows}
    texts = defaultdict(list)
    for row in train.rows:
        texts[row["text_hash"]].append(row["id"])
    collisions = []
    for row in validation.rows:
        if row["id"] in ids or row["text_hash"] in texts:
            collisions.append({"validation_id": row["id"], "train_ids": texts.get(row["text_hash"], [])[:3], "text": row.get("text", "")[:160]})
            if len(collisions) == 5:
                break
    if collisions:
        raise ValueError("train/validation leakage; split by sentence/text_id across BOTH voices. Examples: " + json.dumps(collisions, ensure_ascii=False))


@torch.no_grad()
def validate(system, dataset, indices, device, weights, batch_size=8):
    """Held-out metrics on a fixed subset, with the decoder conditioned on the recorded prosody
    (``teacher_forced``) and on its own (``predicted``), both with recorded durations and pitch."""
    system.eval()
    order = sorted(indices, key=lambda i: dataset.lengths[i])
    totals, weight = defaultdict(float), 0
    for start in range(0, len(order), batch_size):
        batch = collate([dataset[i] for i in order[start:start + batch_size]], device)
        size = len(batch["frame_lengths"])
        for name, probability in (("teacher_forced", 1.0), ("predicted", 0.0)):
            _, metrics, _ = system.objective(batch, probability, weights, random_phase=False)
            totals[f"validation_{name}_mel"] += float(metrics["mel"]) * size
            totals[f"validation_{name}_stft"] += float(metrics["stft"]) * size
        for key in ("duration", "pause_accuracy", "pause_length_ratio", "pitch_error_semitones", "pitch_spread_ratio", "voicing_accuracy",
                    "duration_length_ratio", "duration_length_error"):
            totals["validation_" + key] += float(metrics[key]) * size
        weight += size
    system.train()
    return {key: value / weight for key, value in totals.items()}


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def checkpoint_main(argv=None):
    parser = argparse.ArgumentParser(prog="chibi-tts checkpoint", description="Write the checkpoint folder of a training state "
                                     "with the identity of its run.")
    parser.add_argument("state", type=Path, help="a training state, such as runs/x/last.pt")
    parser.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    state = read_state(args.state)
    save_checkpoint(args.folder, model_from_state(args.state), state["identity"], state["step"])
    print(f"wrote {args.folder}: step {state['step']}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="chibi-tts train", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=Path, required=True, help="annotations of the training clips (train.jsonl)")
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--voices", help="a new model's voices in order, comma-separated")
    parser.add_argument("--config", type=Path, help="a JSON file of every Config field, for a new model or for voices added")
    parser.add_argument("--identity", type=Path, help="JSON with the checkpoint's name, version, license and data (a run from "
                        "another run's state takes the other's without it)")
    parser.add_argument("--init-from", type=Path, help="start from another run's state, on these annotations; --config may add voices")
    parser.add_argument("--resume", type=Path, help="continue a run exactly (same recipe, data and configuration)")
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--recipe", type=Path, help="JSON changing keys of the recipe, for small runs")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--max-seconds", type=float, default=math.inf, help="save and stop after this long")
    parser.add_argument("--save-every", type=int, default=SAVE_EVERY, help="steps between saved states (each saves "
                        "last.pt after a validation)")
    parser.add_argument("--modal", action="store_true", help="train on Modal; the paths are then in its Volume")
    argv = sys.argv[1:] if argv is None else list(argv)
    args = parser.parse_args(argv)
    if args.steps < 1 or args.max_seconds <= 0 or args.save_every < 1:
        parser.error("steps, the time limit and the steps between saves must be positive")
    if args.resume and (args.init_from or args.identity or args.config or args.voices or args.recipe):
        parser.error("--resume continues a run as it was: no --init-from, --identity, --config, --voices or --recipe")
    if args.init_from and args.voices:
        parser.error("a run from another run's state takes its voices (--config may add voices after them)")
    if not args.resume and not args.init_from and not (args.identity and bool(args.config) != bool(args.voices)):
        parser.error("a new model needs --identity and either --config or --voices")
    if args.modal:
        from .modal.app import train_on_modal
        return train_on_modal(argv)
    train(args)


def train(args):
    if args.resume:
        state = read_state(args.resume, args.device)
    elif args.init_from:
        state = read_state(args.init_from, args.device)
    else:
        state = None
    if args.config:
        c = Config.from_dict(json.loads(args.config.read_text()))
    elif args.voices:
        c = Config(voices=tuple(args.voices.split(",")))
    else:
        c = Config.from_dict(state["config"])
    recipe = dict(state["recipe"]) if args.resume else {**RECIPE, **(read_json(args.recipe, RECIPE) if args.recipe else {})}
    torch.manual_seed(recipe["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cuda = str(args.device).startswith("cuda")
    training, validation = AnnotatedDataset(args.train, c), AnnotatedDataset(args.validation, c)
    check_leakage(training, validation)
    if training.annotation != validation.annotation:
        raise ValueError("train and validation manifests come from different annotation runs")
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise FileExistsError(f"{args.output} is not empty; use --resume or a new directory")
    pool = list(range(len(training)))
    validation_indices = balanced_indices(validation, recipe["validation_size"])
    training.preload(pool)
    validation.preload(validation_indices)
    system, critics = TrainingSystem(c).to(args.device), Discriminators().to(args.device)
    optimizer = torch.optim.AdamW(system.parameters(), lr=recipe["learning_rate"], betas=(0.8, 0.99), weight_decay=0.01)
    critic_optimizer = torch.optim.AdamW(critics.parameters(), lr=recipe["learning_rate"], betas=(0.8, 0.99), weight_decay=0.0)
    sampler = BucketSampler(training.lengths, recipe["batch_frames"], recipe["max_batch"], recipe["seed"])
    fingerprints = [training.fingerprint, validation.fingerprint]
    step = 0
    if args.resume:
        if state["annotation"] != training.annotation or state["datasets"] != fingerprints:
            raise ValueError("the data differ from the run's (use --init-from to start a new run from it)")
        system.load_state_dict(state["system"])
        critics.load_state_dict(state["critics"])
        optimizer.load_state_dict(state["optimizer"])
        critic_optimizer.load_state_dict(state["critic_optimizer"])
        sampler.load_state(state["sampler"])
        torch.set_rng_state(state["torch_rng"].cpu())
        if cuda and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda_rng"]])
        identity, step = state["identity"], state["step"]
    elif args.init_from:
        old = Config.from_dict(state["config"])
        new_voices = added_voices(old, c)
        if new_voices is None:
            raise ValueError("the state has another model configuration (a new one may only add voices after the existing ones)")
        load_with_new_voices(system, state["system"], len(old.voices))
        # Trained critics come along, so a run in the adversarial phase does not start with untrained ones.
        if state["step"] > state["recipe"]["gan_start"]:
            critics.load_state_dict(state["critics"])
            critic_optimizer.load_state_dict(state["critic_optimizer"])
        identity = read_identity(args.identity) if args.identity else state["identity"]
        step = state["step"]
        recipe["branched_from"] = {"step": step, "recipe": state["recipe"], "datasets": state["datasets"],
                                   "annotation": state["annotation"], "new_voices": new_voices}
    else:
        identity = read_identity(args.identity)
        recipe["branched_from"] = None
    if step >= args.steps:
        raise ValueError(f"the state is already at step {step}")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(c.to_dict(), indent=2) + "\n")
    (args.output / "recipe.json").write_text(json.dumps({**recipe, "annotation": training.annotation, "train_utterances": len(pool),
                                                         "datasets": fingerprints}, indent=2) + "\n")
    print(json.dumps({"parameters": sum(p.numel() for p in system.model.parameters()), "train_utterances": len(pool),
                      "start_step": step, "device": str(args.device), "from": str(args.init_from or args.resume or "")}), flush=True)

    def save(record):
        # Validation draws random numbers; the run goes on from the state before it, so that where it stops does not
        # change what it learns.
        rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state_all() if cuda else None
        record.update(validate(system, validation, validation_indices, args.device, recipe["weights"]))
        torch.set_rng_state(rng)
        if cuda:
            torch.cuda.set_rng_state_all(cuda_rng)
        atomic_save({"format": TRAINING_FORMAT, "config": c.to_dict(), "input": annotation_identity(), "identity": identity,
                     "annotation": training.annotation, "step": step, "datasets": fingerprints, "recipe": recipe,
                     "system": system.state_dict(), "critics": critics.state_dict(), "optimizer": optimizer.state_dict(),
                     "critic_optimizer": critic_optimizer.state_dict(), "sampler": sampler.state(), "torch_rng": rng,
                     "cuda_rng": cuda_rng}, args.output / "last.pt")

    start = time.monotonic()
    system.train()
    window, window_steps, window_start = defaultdict(float), 0, time.monotonic()
    interrupted = []

    def interrupt(signum, frame):
        interrupted.append(True)
        signal.signal(signal.SIGINT, signal.default_int_handler)     # a second Ctrl-C stops at once
    handled = threading.current_thread() is threading.main_thread()
    previous = signal.signal(signal.SIGINT, interrupt) if handled else None
    try:
        while step < args.steps:
            parts = split_batch(sampler.next(), training.lengths, recipe.get("micro_batch_frames"))
            if len(parts) == 1:
                batch = collate([training[pool[i]] for i in parts[0]], args.device)
                metrics = optimize_step(system, critics, optimizer, critic_optimizer, batch, step, recipe)
            else:
                batches = [collate([training[pool[i]] for i in part], args.device) for part in parts]
                metrics = accumulate_step(system, critics, optimizer, critic_optimizer, batches, step, recipe)
            step += 1
            for key, value in metrics.items():
                window[key] += value
            window_steps += 1
            elapsed = time.monotonic() - start
            stop = bool(interrupted) or elapsed >= args.max_seconds or step == args.steps
            keep = stop or step % args.save_every == 0
            if step % LOG_EVERY == 0 or keep:
                if cuda:
                    torch.cuda.synchronize()
                seconds = max(time.monotonic() - window_start, 1e-9)
                record = {key: (value if key in ("frames", "utterances") else value / window_steps) for key, value in window.items()}
                record.update(step=step, elapsed_seconds=elapsed, steps_per_second=window_steps / seconds,
                              audio_seconds_per_second=window["frames"] * c.hop / c.sample_rate / seconds,
                              learning_rate=optimizer.param_groups[0]["lr"])
                if keep:
                    save(record)
                with (args.output / "metrics.jsonl").open("a") as stream:
                    stream.write(json.dumps(record) + "\n")
                print(json.dumps(record), flush=True)
                window, window_steps, window_start = defaultdict(float), 0, time.monotonic()
            if stop:
                break
    finally:
        if handled:
            signal.signal(signal.SIGINT, previous)
    if interrupted:
        print(f"stopped at step {step}; continue with --resume {args.output / 'last.pt'}", flush=True)
