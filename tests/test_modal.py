"""What the Modal app sends to its functions. Nothing runs on Modal."""
import json

import pytest

app = pytest.importorskip("chibi_tts.modal.app")


def test_training_paths_go_to_the_volume_and_files_are_read_here(tmp_path):
    (tmp_path / "identity.json").write_text(json.dumps({"name": "x"}))
    arguments, files = app.volume_arguments(["--train", "/vol/data/main/annotations-l1/train.jsonl", "--validation=data/a/validation.jsonl",
                                             "--output", "runs/a", "--identity", str(tmp_path / "identity.json"), "--steps", "5", "--modal"])
    # Paths are in this repository's folder of the Volume; one under /vol/ is taken as it is.
    assert arguments == ["--train", "/vol/data/main/annotations-l1/train.jsonl", "--validation", "/vol/chibi-tts/data/a/validation.jsonl",
                         "--output", "/vol/chibi-tts/runs/a",
                         "--steps", "5", "--max-seconds", str(23 * 3600), "--device", "cuda"]
    assert files == {"--identity": {"name": "x"}}


def test_a_preempted_run_continues_from_its_own_state(tmp_path):
    (tmp_path / "run").mkdir()
    started = ["--output", str(tmp_path / "run"), "--init-from", "base/last.pt", "--voices", "a,b", "--steps", "9"]
    assert app.continued(started) == started                         # nothing saved yet: start as asked
    (tmp_path / "run" / "last.pt").write_bytes(b"")
    assert app.continued(started) == ["--output", str(tmp_path / "run"), "--steps", "9", "--resume", str(tmp_path / "run" / "last.pt")]
