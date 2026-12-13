"""Add a voice to a trained model from a recording of it.

    chibi-tts add-voice --voice me --reference me.wav --base base/ --work work/me --yomi YOMI --yomi-words WORDS

1. reference: the teacher's voice from the recording (10 to 30 seconds of one speaker, a voice you may
   use), and two sentences spoken with it into reference/preview-*.wav. ``--stop-after reference``
   stops here, to listen before the rest runs.
2. texts: ``--sentences`` training sentences of the corpus and ``--held-out`` each for validation and
   test, in an order fixed by the voice's name. About 670 sentences make an hour of speech.
3. teacher: the teacher speaks them, every clip is checked to say its text, and failed clips are made again once.
4. data: the new clips with as many of the base's own clips, taken in turn from each of its voices, prepared and
   annotated together, so that the base's voices are not forgotten.
5. train: the base's training checkpoint fine-tuned for ``--steps`` with the voice added after its
   voices, starting from their mean. Ctrl-C stops it; the same command continues.
6. model: the phase noise of the new voice measured against its teacher (the base's voices keep
   theirs), written into the checkpoint model/.

The base is a folder with last.pt (a training state), model/ (its published checkpoint) and replay/ (clips of its
voices with manifest.jsonl). Every step keeps what it has written in ``--work``. Ctrl-C, or ``--minutes`` running out,
stops the run where it is (training first saves its state) with exit status 75; the same command continues it.

Phase noise: a pulse train through a filter repeats the same waveform every period, while a recorded voice changes
shape a little from one period to the next above about 1 kHz; a voice whose student repeats more than its teacher
sounds robotic. For every other voiced frame the correlation of one period with the next is measured per band, and the
median over a voice's test clips is compared. The student reads the clips with the teacher's durations. The chosen
depth is the smallest at which the student repeats no more than its teacher in the 1-2.5 and 2.5-5 kHz bands; it is a
starting point for listening, and ``--set`` overrides it.
"""
import argparse
import dataclasses
import hashlib
import json
from pathlib import Path
import signal
import time

import torch

from . import config as checkpoint
from .prepare.dataset import SPLITS, Local, make_teacher_data, read_jsonl, split_manifests, write_jsonl
from .prepare.teacher import PRECISIONS, TEACHERS

STEPS = ("reference", "texts", "teacher", "data", "train", "model")
UNFINISHED = 75     # EX_TEMPFAIL: stopped before the end; the same command continues
PREVIEWS = ("おはよう。今日は少し寒いから、上着を持っていってね。", "明日の会議は、午後三時から第二会議室で行われる予定です。")
CORPUS = Path(__file__).resolve().parent / "corpus" / "texts.jsonl"


def ordered(rows, key):
    return sorted(rows, key=lambda r: hashlib.sha256(f"{key}:{r['text_id'] if 'text_id' in r else r['id']}".encode()).hexdigest())


def choose_texts(rows, voice, train, held_out):
    """``train`` sentences of the train split and ``held_out`` of each of validation and test, in an order
    fixed by ``voice`` (more sentences take the same ones and more), each in its own split."""
    wanted = {"train": train, "validation": held_out, "test": held_out}
    chosen = []
    for split, number in wanted.items():
        rows_of_split = [r for r in ordered(rows, voice) if r["split"] == split][:number]
        if len(rows_of_split) < number:
            raise ValueError(f"the corpus has only {len(rows_of_split)} {split} sentences")
        chosen += [{**r, "voices": [voice]} for r in rows_of_split]
    return chosen


def choose_replay(rows, counts):
    """Clips per split taken in turn from each voice, in a fixed order."""
    chosen = []
    for split, count in counts.items():
        by_voice = {}
        for row in ordered([r for r in rows if r["split"] == split], "chibi-tts"):
            by_voice.setdefault(row["voice_id"], []).append(row)
        queues = [by_voice[v] for v in sorted(by_voice)]
        taken = 0
        while taken < count and any(queues):
            for queue in queues:
                if queue and taken < count:
                    chosen.append(queue.pop(0))
                    taken += 1
    return chosen


def main(argv=None):
    parser = argparse.ArgumentParser(prog="chibi-tts add-voice", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--voice", required=True, help="the new voice's name (letters, digits, - and _)")
    parser.add_argument("--reference", type=Path, action="append", default=[], help="a recording of the voice; repeatable")
    parser.add_argument("--base", type=Path, required=True, help="the folder of the model to add the voice to "
                        "(with --modal, its name under chibi-tts/bases/ in the Volume)")
    parser.add_argument("--work", type=Path, required=True, help="a folder for this voice's files")
    parser.add_argument("--yomi", type=Path, required=True, help="the chibi-yomi checkpoint folder that reads the texts "
                        "(with --modal, a local folder that is uploaded)")
    parser.add_argument("--yomi-words", type=Path, required=True, help="chibi-yomi's English word dictionary")
    parser.add_argument("--sentences", type=int, default=700, help="training sentences for the new voice")
    parser.add_argument("--held-out", type=int, default=24, help="sentences for each of validation and test")
    parser.add_argument("--steps", type=int, default=1000, help="fine-tuning steps; a larger number later continues the run")
    parser.add_argument("--set", action="append", default=[], metavar="VOICE=RADIANS", help="a voice's phase noise by ear")
    parser.add_argument("--stop-after", choices=STEPS)
    parser.add_argument("--modal", action="store_true", help="run the steps on Modal instead of this computer")
    parser.add_argument("--teacher", choices=TEACHERS, default="speech.cpp",
                        help="the teacher on this computer: Irodori-TTS v4.1-Small with speech.cpp on the GPU, or "
                        "Irodori-TTS v5-Small-MF at 4 steps with irodori-cpu on the CPU")
    parser.add_argument("--teacher-threads", type=int, help="irodori-cpu's threads (default: every CPU the "
                        "system reports; fewer when the CPU time is capped below that, as on Muse's VM, where 2 is fastest)")
    parser.add_argument("--teacher-precision", choices=PRECISIONS, help="irodori-cpu's precision (default f32, the "
                        "closest to the official model; int8 is about 2.7 times as fast and needs AVX512_VNNI)")
    parser.add_argument("--minutes", type=float, help="stop after about this long, keeping what is done, with exit "
                        "status 75; the same command continues")
    args = parser.parse_args(argv)
    if not args.voice.replace("-", "").replace("_", "").isalnum() or not args.voice.isascii():
        parser.error("--voice may hold letters, digits, - and _ only")
    if args.modal and (args.teacher != "speech.cpp" or args.minutes is not None):
        parser.error("--modal runs the official Irodori-TTS on Modal; --teacher and --minutes are for this computer")
    if (args.teacher_threads is not None or args.teacher_precision) and args.teacher != "irodori-cpu":
        parser.error("--teacher-threads and --teacher-precision are for --teacher irodori-cpu")
    if args.minutes is not None and args.minutes <= 0:
        parser.error("--minutes must be positive")
    if args.modal:
        from .modal.app import add_voice_on_modal
        add_voice_on_modal(args)
    else:
        add_voice(args, Local(args.yomi, args.yomi_words, teacher=args.teacher, threads=args.teacher_threads,
                              precision=args.teacher_precision or "f32"))


def voice_identity(card, voice):
    """The checkpoint identity of the base ``card`` with ``voice`` added."""
    return {"name": f"{card['name']}+{voice}", "version": card["version"], "license": card["license"],
            "data": card["data"] + [{"name": f"the recording of {voice}", "source": "given to chibi-tts add-voice",
                                     "use": f"the teacher's voice of {voice}"}]}


class Unfinished(Exception):
    """Training returned before its last step: stopped by Ctrl-C or by the time limit."""


def add_voice(args, backend):
    started = time.time()

    def log(message):
        print(f"[{time.time() - started:7.1f}s] {message}", flush=True)
    backend.log = log
    if args.minutes:
        # Muse's VM keeps a process only while its agent waits on a command (2026-12-12: a background loop stopped
        # within a minute of the agent's last command), so a run there goes in parts that each end in time. The limit
        # stops the run as Ctrl-C does; training then saves its state.
        signal.signal(signal.SIGALRM, lambda *_: signal.raise_signal(signal.SIGINT))
        signal.setitimer(signal.ITIMER_REAL, args.minutes * 60)
    try:
        run_steps(args, backend, log)
    except (KeyboardInterrupt, Unfinished):
        log("stopped before the end; run the same command again to continue")
        raise SystemExit(UNFINISHED)
    finally:
        if args.minutes:
            signal.setitimer(signal.ITIMER_REAL, 0)


def run_steps(args, backend, log):
    from .train import model_from_state, read_state, save_checkpoint
    work, voice = args.work.expanduser(), args.voice

    def done(step):
        if args.stop_after == step:
            log(f"stopped after {step}; run the same command again to continue")
            raise SystemExit(0)

    base = read_state(args.base / "last.pt")
    published, card = checkpoint.read(args.base / "model")
    old = checkpoint.Config.from_dict(base["config"])
    if voice in old.voices:
        raise SystemExit(f"the base already has the voice {voice}")
    config = dataclasses.replace(old, voices=old.voices + (voice,), phase_noise=())
    identity = voice_identity(card, voice)

    # 1. The teacher's voice and the previews.
    reference = work / "reference"
    if not (reference / "preview-1.wav").exists():
        if not args.reference and not reference.exists():
            raise SystemExit("give --reference, a recording of the voice")
        voice_file = backend.make_voice(args.reference, reference)
        previews = [{"id": f"preview-{n}", "text": text, "voice_id": voice, "seed": 1, "split": "preview", "text_id": f"preview-{n}"}
                    for n, text in enumerate(PREVIEWS)]
        backend.speak(previews, {voice: voice_file}, reference / "previews")
        for n in range(len(PREVIEWS)):
            (reference / "previews" / "wav48" / f"preview-{n}.wav").replace(reference / f"preview-{n}.wav")
        log(f"listen to {reference}/preview-*.wav before the rest runs")
    voice_file = backend.make_voice(args.reference, reference)
    done("reference")

    # 2. The sentences.
    texts = work / "texts.jsonl"
    if not texts.exists():
        write_jsonl(texts, choose_texts(read_jsonl(CORPUS), voice, args.sentences, args.held_out))
    done("texts")

    # 3. The teacher's speech, checked.
    accepted = make_teacher_data(read_jsonl(texts), {voice: voice_file}, work / "teacher", backend, log=log)
    new = [{**row, "audio": str(accepted.parent / row["audio"])} for row in read_jsonl(accepted)]
    done("teacher")

    # 4. The new clips with some of the base's, prepared and annotated.
    data = work / "data"
    if not (data / "annotations" / "summary.json").exists():
        trained = sum(row["split"] == "train" for row in new)
        held = 20 * len(old.voices)
        replay = choose_replay(read_jsonl(args.base / "replay" / "manifest.jsonl"),
                               {"train": trained, "validation": held, "test": held})
        replay = [{**row, "audio": str(args.base / "replay" / row["audio"])} for row in replay]
        split_manifests(new + replay, data)
        log(f"data: {trained} new training clips and {len(replay)} of the base's")
    annotations = backend.features(data, config.voices)
    summary = json.loads((annotations / "summary.json").read_text())["splits"]
    log("data: " + json.dumps({split: summary[split]["accepted_by_voice"] for split in SPLITS}))
    done("data")

    # 5. Fine-tuning.
    run = work / "run"
    target = int(base["step"]) + args.steps
    finished = (run / "last.pt").exists() and read_state(run / "last.pt")["step"] >= target
    if not finished:
        backend.train(run, annotations, config, target, args.base / "last.pt", identity)
        if read_state(run / "last.pt")["step"] < target:
            raise Unfinished
    done("train")

    # 6. Phase noise and the model.
    model = model_from_state(run / "last.pt")
    kept = dict(zip(published.voices, published.phase_noise))
    depths = {**kept, voice: choose(measure(model, annotations, voice)), **parse_depths(args.set)}
    log("phase noise: " + ", ".join(f"{v}={depths.get(v, 0.0):g}" for v in config.voices))
    save_checkpoint(work / "model", set_phase_noise(model, depths), identity, model.step)
    log(f"done: {work / 'model'}\n"
        f"  chibi-tts speak --model {work / 'model'} --yomi {args.yomi} --yomi-words {args.yomi_words} --voice {voice} "
        f"--text 'こんにちは。' --output {voice}.wav")


def set_phase_noise(model, depths):
    """``model`` with phase noise in radians per voice name; voices not named get none."""
    unknown = set(depths) - set(model.config.voices)
    if unknown:
        raise ValueError(f"the model has no voice {', '.join(sorted(unknown))}; it has {', '.join(model.config.voices)}")
    model.config = dataclasses.replace(model.config, phase_noise=tuple(float(depths.get(name, 0.0)) for name in model.config.voices))
    model.vocoder.config = model.config
    return model


def parse_depths(items):
    depths = {}
    for item in items:
        name, separator, value = item.partition("=")
        if not separator:
            raise ValueError(f"expected VOICE=RADIANS, got {item!r}")
        depths[name] = float(value)
    return depths


BANDS = ((80, 1000), (1000, 2500), (2500, 5000), (5000, 9000))
COMPARED = (1, 2)
DEPTHS = tuple(round(0.2 * i, 1) for i in range(11))
# Medians over 20 clips move by about 0.005 between sets of clips.
TOLERANCE = 0.01


def period_sameness(wave, pitch, voiced, sample_rate, hop, reference_hz=200.0, every=2):
    """Per band of ``BANDS``: the period-to-period correlations of the voiced frames.
    ``pitch`` is log(F0 / reference_hz) per frame and ``voiced`` is positive on voiced frames."""
    import numpy as np
    import scipy.signal as signal
    wave = np.asarray(wave, dtype=np.float64)
    out = []
    for low, high in BANDS:
        x = signal.sosfiltfilt(signal.butter(4, (low, high), btype="bandpass", fs=sample_rate, output="sos"), wave)
        values = []
        for t in range(0, len(pitch), every):
            if voiced[t] <= 0:
                continue
            period = int(round(sample_rate / (reference_hz * float(np.exp(pitch[t])))))
            start = t * hop
            if period < 10 or start + 3 * period >= len(x):
                continue
            first = x[start:start + period]
            energy = float(first @ first)
            if energy < 1e-10:
                continue
            lags = range(int(0.92 * period), int(1.08 * period) + 1)
            windows = np.stack([x[start + lag:start + lag + period] for lag in lags])
            norms = np.sqrt(energy * np.einsum("ij,ij->i", windows, windows))
            correlations = np.where(norms > 0, windows @ first / np.where(norms > 0, norms, 1), -1.0)
            values.append(float(correlations.max()))
        out.append(values)
    return out


def _median(values):
    import numpy as np
    return float(np.median(values)) if values else float("nan")


def measure(model, annotations, voice, clips=20):
    """{"teacher": [per band], "student": {depth: [per band]}}: medians over up to ``clips`` test clips of ``voice``."""
    from .data import feature_root
    from .infer import synthesize
    c = model.config
    root = feature_root(annotations)
    rows = [row for row in read_jsonl(Path(annotations) / "test.jsonl") if row["speaker"] == voice][:clips]
    if not rows:
        raise ValueError(f"no test clips of {voice} in {annotations}")
    teacher, student = [[] for _ in BANDS], {depth: [[] for _ in BANDS] for depth in DEPTHS}
    speaker = torch.tensor([c.voices.index(voice)])
    for row in rows:
        stored = torch.load(root / row["path"], map_location="cpu", weights_only=True)
        prosody = stored["prosody"].numpy()
        for band, values in enumerate(period_sameness(stored["wave"].numpy(), prosody[:, 0], prosody[:, 1], c.sample_rate, c.hop,
                                                      c.pitch_reference_hz)):
            teacher[band] += values
        tokens, stress = torch.tensor([row["tokens"]]), torch.tensor([row["stress"]])
        for depth in DEPTHS:
            out = synthesize(model, tokens, stress, speaker, torch.tensor([tokens.shape[1]]), fixed_durations=torch.tensor([row["durations"]]),
                             phase_noise=tuple(depth if name == voice else 0.0 for name in c.voices))
            prosody = out["prosody"][0].numpy()
            for band, values in enumerate(period_sameness(out["wave"][0, :int(out["samples"][0])].numpy(), prosody[:, 0], prosody[:, 1],
                                                          c.sample_rate, c.hop, c.pitch_reference_hz)):
                student[depth][band] += values
    return {"teacher": [_median(v) for v in teacher], "student": {depth: [_median(v) for v in values] for depth, values in student.items()}}


def choose(measured, compared=COMPARED, tolerance=TOLERANCE):
    """The smallest depth at which the student is no more alike than the teacher (within ``tolerance``)
    in the ``compared`` bands; the largest depth tried when none is."""
    teacher, student = measured["teacher"], measured["student"]
    depths = sorted(student)
    for depth in depths:
        if all(student[depth][band] <= teacher[band] + tolerance for band in compared):
            return depth
    return depths[-1]
