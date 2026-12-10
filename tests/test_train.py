"""Training runs through the command: resuming, and starting from another run's state with a voice added."""
import dataclasses
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest

import pytest
import torch

from chibi_tts.infer import load
from chibi_tts.config import Config
from chibi_tts.train import TRAINING_FORMAT, atomic_save, balanced_indices, check_leakage
from conftest import small_config, write_annotations

IDENTITY = {"name": "test", "version": "1", "license": "Apache-2.0", "data": [{"name": "synthetic", "use": "everything"}]}
# Small batches, and the adversarial phase from the second step, so that a few steps go through all of training.
RECIPE = {"batch_frames": 200, "max_batch": 2, "gan_start": 1, "warmup": 2, "teacher_hold": 1, "teacher_ramp": 1, "crop_samples": 4096,
          "crops": 1, "validation_size": 2}
ENV = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "CHIBI_TTS_COMMIT": "test"}
COMMAND = str(Path(sys.executable).parent / "chibi-tts")


def run(*arguments, fails=False, cwd=None):
    result = subprocess.run([COMMAND, "train", *map(str, arguments), "--device", "cpu"], capture_output=True, text=True, env=ENV,
                            timeout=600, cwd=cwd)
    assert (result.returncode != 0) == fails, result.stdout + result.stderr
    return result


def test_a_resumed_run_is_the_run_that_was_not_stopped_and_a_run_may_add_voices(tmp_path):
    c = small_config()
    for name, value in (("config.json", c.to_dict()), ("identity.json", IDENTITY), ("recipe.json", RECIPE)):
        (tmp_path / name).write_text(json.dumps(value))
    data = ["--train", write_annotations(tmp_path, c, "train"), "--validation", write_annotations(tmp_path, c, "validation")]
    new = [*data, "--config", tmp_path / "config.json", "--identity", tmp_path / "identity.json", "--recipe", tmp_path / "recipe.json"]
    run(*new, "--output", tmp_path / "resumed", "--steps", 2)
    run(*data, "--output", tmp_path / "resumed", "--steps", 3, "--resume", tmp_path / "resumed/last.pt")
    run(*new, "--output", tmp_path / "continuous", "--steps", 3)
    resumed = torch.load(tmp_path / "resumed/last.pt", weights_only=True)
    continuous = torch.load(tmp_path / "continuous/last.pt", weights_only=True)
    assert resumed["step"] == 3 and resumed["format"] == TRAINING_FORMAT and resumed["recipe"]["batch_frames"] == 200
    for key, value in resumed["system"].items():
        assert torch.equal(value, continuous["system"][key]), key
    assert "validation_predicted_mel" in json.loads((tmp_path / "resumed/metrics.jsonl").read_text().splitlines()[-1])
    subprocess.run([COMMAND, "checkpoint", str(tmp_path / "resumed/last.pt"), str(tmp_path / "resumed/model")], check=True, env=ENV)
    model = load(tmp_path / "resumed/model")
    assert model.config == c and model.card["name"] == "test" and model.card["step"] == 3
    assert model.card["source"]["commit"] == "test"
    atomic_save({**resumed, "format": 0}, tmp_path / "old.pt")       # a state of another form is refused
    assert "format" in run(*data, "--output", tmp_path / "resumed", "--steps", 4, "--resume", tmp_path / "old.pt", fails=True).stderr

    # A run from that state may add a voice after the existing ones and train on its clips, with its own identity.
    added = dataclasses.replace(c, voices=c.voices + ("added",), phase_noise=())
    (tmp_path / "added.json").write_text(json.dumps(added.to_dict()))
    (tmp_path / "added-identity.json").write_text(json.dumps({**IDENTITY, "name": "test+added"}))

    def with_new_voice(row):
        if row["id"].endswith(("0", "2")):
            row["speaker"] = "added"
    more = ["--train", write_annotations(tmp_path / "more", added, "train", annotation="more", edit=with_new_voice),
            "--validation", write_annotations(tmp_path / "more", added, "validation", annotation="more", edit=with_new_voice)]
    run(*more, "--config", tmp_path / "added.json", "--identity", tmp_path / "added-identity.json", "--recipe", tmp_path / "recipe.json",
        "--output", tmp_path / "grown", "--steps", 5, "--init-from", tmp_path / "resumed/last.pt")
    grown = torch.load(tmp_path / "grown/last.pt", weights_only=True)
    assert grown["recipe"]["branched_from"]["new_voices"] == ["added"]
    voices = grown["system"]["model.voices.weight"]
    assert voices.shape[0] == 3 and not torch.equal(voices[2], voices[0])
    subprocess.run([COMMAND, "checkpoint", str(tmp_path / "grown/last.pt"), str(tmp_path / "grown/model")], check=True, env=ENV)
    checkpoint = load(tmp_path / "grown/model")
    assert checkpoint.config.voices == c.voices + ("added",) and checkpoint.card["name"] == "test+added"
    # Voices put in another order would mix up the trained ones.
    swapped = dataclasses.replace(c, voices=("added",) + c.voices, phase_noise=())
    (tmp_path / "added.json").write_text(json.dumps(swapped.to_dict()))
    failed = run(*more, "--config", tmp_path / "added.json", "--output", tmp_path / "swapped", "--steps", 5, "--init-from",
                 tmp_path / "resumed/last.pt", fails=True)
    assert "only add voices after the existing ones" in failed.stderr


def test_a_run_whose_batches_are_split_for_memory_trains_through_the_adversarial_phase(tmp_path):
    c = small_config()
    # Each utterance has about 60 frames, so a batch of two goes in two parts.
    for name, value in (("config.json", c.to_dict()), ("identity.json", IDENTITY), ("recipe.json", {**RECIPE, "micro_batch_frames": 70})):
        (tmp_path / name).write_text(json.dumps(value))
    run("--train", write_annotations(tmp_path, c, "train"), "--validation", write_annotations(tmp_path, c, "validation"),
        "--config", tmp_path / "config.json", "--identity", tmp_path / "identity.json", "--recipe", tmp_path / "recipe.json",
        "--output", tmp_path / "run", "--steps", 3)
    record = json.loads((tmp_path / "run/metrics.jsonl").read_text().splitlines()[-1])
    assert math.isfinite(record["discriminator"]) and math.isfinite(record["loss"])
    state = torch.load(tmp_path / "run/last.pt", weights_only=True)
    assert all(torch.isfinite(value).all() for value in state["system"].values())


@pytest.mark.parametrize("arguments", [["--voices", "a,b"], ["--identity", "identity.json"],
                                       ["--identity", "identity.json", "--voices", "a,b", "--config", "config.json"]])
def test_a_new_model_needs_its_identity_and_its_voices(tmp_path, arguments):
    result = subprocess.run([COMMAND, "train", "--train", "t.jsonl", "--validation", "v.jsonl", "--output",
                             str(tmp_path / "run"), *arguments], capture_output=True, text=True, env=ENV, cwd=tmp_path)
    assert result.returncode == 2 and "--identity" in result.stderr


def test_new_voices_start_from_the_mean_of_the_known_ones():
    from chibi_tts.losses import TrainingSystem
    from chibi_tts.train import load_with_new_voices
    old = TrainingSystem(small_config())
    new = TrainingSystem(small_config(voices=("yamato", "mio", "added")))
    load_with_new_voices(new, old.state_dict(), 2)
    for name in ("voices", "frame_voices"):
        table, before = getattr(new.model, name).weight, getattr(old.model, name).weight
        assert torch.equal(table[:2], before) and torch.allclose(table[2], before.mean(0))
    assert torch.equal(new.model.encoder.norm.weight, old.model.encoder.norm.weight)


class SelectionTests(unittest.TestCase):
    def test_balanced_selection_and_leakage_report(self):
        first, second = sorted(Config(voices=("yamato", "mio")).voices)                       # voices take turns in the order of their names
        rows = [{"speaker": second}] * 8 + [{"speaker": first}] * 8
        indices = balanced_indices(SimpleNamespace(rows=rows), 4)
        self.assertEqual([rows[i]["speaker"] for i in indices], [first, second, first, second])
        train = SimpleNamespace(rows=[{"id": f"a_{first}", "text_hash": "same", "text": "こんにちは。"}])
        validation = SimpleNamespace(rows=[{"id": f"a_{second}", "text_hash": "same", "text": "こんにちは。"}])
        with self.assertRaisesRegex(ValueError, f"a_{second}.*a_{first}"):
            check_leakage(train, validation)
