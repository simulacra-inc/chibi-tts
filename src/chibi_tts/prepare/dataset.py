"""Teacher data for a list of texts: speech, a check that each clip says its text, other seeds for the
clips that fail, and the features and annotations of the clips that pass.

    chibi-tts prepare dataset --texts texts.jsonl --voice me=me.wav --yomi YOMI --yomi-words WORDS --output data/me

A text row has ``text_id``, ``text`` and ``split``, and may list its ``voices``. chibi-yomi (``--yomi``, its checkpoint
folder, and ``--yomi-words``, its English word dictionary) reads the texts for the check and the annotations. Each step
keeps what it has written, so a stopped run continues where it was.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import time


SPLITS = ("train", "validation", "test")


def read_jsonl(path):
    # Split on line feeds only: other Unicode line separators inside a text are part of it.
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + ".tmp")
    temporary.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    temporary.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def recover(path):
    """The records of a journal, cutting off a last line that was not written to the end."""
    path = Path(path)
    if not path.exists():
        return []
    records = []
    with path.open("r+b") as stream:
        while True:
            position = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                stream.seek(position)
                stream.truncate()
                stream.flush()
                os.fsync(stream.fileno())
                break
            records.append(json.loads(line))
    return records


def append(stream, value, sync=True):
    """Append one record; ``sync=False`` leaves the fsync to a later record."""
    stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()
    if sync:
        os.fsync(stream.fileno())


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        append(stream, value)
    os.replace(temporary, path)


def seed_for(text_id, voice, attempt=0):
    key = f"{text_id}:{voice}" if attempt == 0 else f"{text_id}:{voice}:{attempt}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 1_000_000


def teacher_jobs(rows, voices, attempt=0):
    """One clip per text and voice: the text's own ``voices``, else ``voices``."""
    return [{"id": f"{row['text_id']}_{voice}", "text": row["text"], "voice_id": voice, "split": row["split"],
             "text_id": row["text_id"], "seed": seed_for(row["text_id"], voice, attempt), "seed_attempt": attempt,
             **{k: row[k] for k in ("origin", "source_license") if k in row}}
            for row in rows for voice in row.get("voices", voices)]


def attempts(folder, retries):
    """Every attempt as (sub-folder, manifest rows by id, passed by id), the first one first."""
    out = []
    for sub in ["", *retries]:
        root = Path(folder) / sub
        manifest = {r["id"]: r for r in read_jsonl(root / "manifest.jsonl")}
        scores = {r["id"]: bool(r["ok"]) for r in read_jsonl(root / "check.jsonl")}
        if set(manifest) - set(scores):
            raise ValueError(f"{root}: {len(set(manifest) - set(scores))} clips have not been checked")
        out.append((sub, manifest, scores))
    return out


def accepted(folder, retries):
    """For each clip the first version that passed, and the clips that never passed."""
    chosen, rejected = {}, []
    tried = attempts(folder, retries)
    for clip in tried[0][1]:
        for sub, manifest, scores in tried:
            if scores.get(clip):
                chosen[clip] = {**manifest[clip], "audio": f"{sub}/{manifest[clip]['audio']}" if sub else manifest[clip]["audio"]}
                break
        else:
            rejected.append(tried[0][1][clip])
    return chosen, rejected


def split_manifests(rows, folder):
    """``manifest.<split>.jsonl`` in ``folder`` for ``chibi-tts prepare``, with audio paths relative to it.
    ``rows`` give their audio as absolute paths (or paths relative to the current directory)."""
    folder = Path(folder)
    by_split = defaultdict(list)
    for row in rows:
        by_split[row["split"]].append({**row, "audio": os.path.relpath(Path(row["audio"]).resolve(), folder.resolve())})
    paths = {}
    for split in SPLITS:
        paths[split] = folder / f"manifest.{split}.jsonl"
        write_jsonl(paths[split], by_split[split])
    return paths


# On the CPU a batch of the recipe's 9000 frames takes about 11 GB, and Muse's VM gives its processes 5.5 GiB. Measured
# on a 4-vCPU AMD EPYC 9B45 (2026-12-10), training alone on add-voice's 1373 clips: 4.97 GB at most at 3000 frames
# a part, which inside add-voice's process went past 5.5 GiB, and 3.89 GB at 2000, both 6.6 s a step.
CPU_MICRO_BATCH_FRAMES = 2000


class Local:
    """Runs every step on this computer: the teacher with speech.cpp, or with irodori-cpu on the CPU (``teacher``,
    with ``threads`` and ``precision``), the rest with PyTorch. ``yomi`` and ``words`` are chibi-yomi's checkpoint
    folder and English word dictionary, which read the texts."""

    def __init__(self, yomi, words, log=print, device="cpu", teacher="speech.cpp", threads=None, precision="f32"):
        self.yomi, self.words, self.log, self.device = Path(yomi), Path(words), log, device
        self.teacher, self.threads, self.precision = teacher, threads, precision

    def make_voice(self, references, folder):
        from .teacher import make_voice
        voice = Path(folder) / "voice.gguf"
        if not voice.exists():
            make_voice(references, voice, self.teacher)
        return voice

    def speak(self, jobs, voice_files, folder):
        from .teacher import speak
        return speak(jobs, voice_files, folder, self.log, self.teacher, self.threads, self.precision)

    def check(self, manifest, output):
        from .align import PhoneRecognizer
        from .teacher import check
        from ..text import reader
        from ..train import default_device
        device = default_device() if self.device == "cpu" else self.device
        return check(manifest, output, PhoneRecognizer(device), reader(self.yomi, self.words), self.log)

    def features(self, folder, voices):
        """Features and annotations of ``folder``'s split manifests."""
        from .annotate import annotate
        from .features import prepare
        from ..config import Config
        from ..text import reader
        folder = Path(folder)
        config = Config(voices=tuple(voices))
        for split in SPLITS:
            record = folder / "features" / f"{split}.preparation.json"
            if not (record.exists() and json.loads(record.read_text())["complete"]):
                self.log(f"features: {split}")
                prepare(folder / f"manifest.{split}.jsonl", folder / "features", split, config)
        if not (folder / "annotations" / "summary.json").exists():
            annotate(folder / "features", folder / "annotations", config, reader(self.yomi, self.words, self.device), self.words,
                     self.device, self.log)
        return folder / "annotations"

    def train(self, run, annotations, config, steps, init_from, identity):
        """``init_from`` with the voices of ``config`` trained on ``annotations`` up to step ``steps`` as the checkpoint
        ``identity``, or the run continued."""
        from ..train import default_device, main as train
        run = Path(run)
        # On the CPU a step takes several seconds, and a VM may be replaced in the middle of the hours training takes.
        arguments = ["--train", annotations / "train.jsonl", "--validation", annotations / "validation.jsonl", "--output", run,
                     "--steps", steps, "--save-every", 100]
        if (run / "last.pt").exists():
            arguments += ["--resume", run / "last.pt"]
        else:
            (run.parent / "run-config.json").write_text(json.dumps(config.to_dict(), indent=1))
            (run.parent / "identity.json").write_text(json.dumps(identity, ensure_ascii=False, indent=1))
            arguments += ["--init-from", init_from, "--config", run.parent / "run-config.json", "--identity", run.parent / "identity.json"]
            if default_device() == "cpu":
                (run.parent / "recipe.json").write_text(json.dumps({"micro_batch_frames": CPU_MICRO_BATCH_FRAMES}))
                arguments += ["--recipe", run.parent / "recipe.json"]
        train([str(a) for a in arguments])


def make_teacher_data(rows, voice_files, folder, backend, log=print):
    """Speak ``rows`` with each voice of ``voice_files``, check every clip, make the failed ones once more with other
    seeds, and write ``manifest.ok.jsonl`` of the clips that passed."""
    folder = Path(folder)
    result = folder / "manifest.ok.jsonl"
    if result.exists():
        return result
    voices = list(voice_files)
    done = []
    for attempt in range(2):
        sub = f"retry-{attempt}" if attempt else ""
        if attempt:
            _, rejected = accepted(folder, done)
            if not rejected:
                break
            texts = {r["text_id"]: {"text_id": r["text_id"], "text": r["text"], "split": r["split"]} for r in rejected}
            for r in rejected:
                texts[r["text_id"]].setdefault("voices", []).append(r["voice_id"])
            jobs = teacher_jobs(texts.values(), voices, attempt)
            log(f"teacher: {len(jobs)} clips again with other seeds ({sub})")
        else:
            jobs = teacher_jobs(rows, voices)
        manifest = backend.speak(jobs, voice_files, folder / sub)
        backend.check(manifest, folder / sub / "check.jsonl")
        if attempt:
            done.append(sub)
    chosen, rejected = accepted(folder, done)
    order = list(attempts(folder, [])[0][1])
    write_jsonl(result, [chosen[c] for c in order if c in chosen])
    log(f"teacher: {len(chosen)} of {len(order)} clips passed the check; {len(rejected)} left out")
    return result


def build(texts, voices, output, backend, log=print):
    """The whole dataset of ``texts`` in ``output``. ``voices`` maps each voice to a recording of it, or to
    a voice file the backend made earlier (.gguf on this computer, .pt on Modal)."""
    output = Path(output)
    voice_files = {name: Path(path) if Path(path).suffix in (".gguf", ".pt") else backend.make_voice([path], output / "voices" / name)
                   for name, path in voices.items()}
    manifest = make_teacher_data(read_jsonl(texts), voice_files, output / "teacher", backend, log)
    split_manifests([{**row, "audio": str(manifest.parent / row["audio"])} for row in read_jsonl(manifest)], output)
    annotations = backend.features(output, list(voices))
    summary = json.loads((annotations / "summary.json").read_text())
    log(json.dumps({split: summary["splits"][split]["accepted_by_voice"] for split in SPLITS}))
    return annotations


def main(argv=None):
    parser = argparse.ArgumentParser(prog="chibi-tts prepare dataset", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--texts", type=Path, required=True, help="JSONL of text_id, text and split")
    parser.add_argument("--voice", action="append", required=True, metavar="NAME=FILE",
                        help="a voice: a recording of it (WAVE, 10 to 30 s), or a voice file made earlier")
    parser.add_argument("--yomi", type=Path, required=True, help="the chibi-yomi checkpoint folder that reads the texts")
    parser.add_argument("--yomi-words", type=Path, required=True, help="chibi-yomi's English word dictionary")
    parser.add_argument("--output", type=Path, required=True,
                        help="the dataset's folder (with --modal, chibi-tts/datasets/<its name> in the Volume)")
    parser.add_argument("--modal", action="store_true", help="run the steps on Modal instead of this computer")
    args = parser.parse_args(argv)
    voices = {}
    for item in args.voice:
        name, separator, path = item.partition("=")
        if not separator:
            parser.error(f"--voice takes NAME=FILE, not {item!r}")
        voices[name] = Path(path)
    if args.modal:
        from ..modal.app import dataset_on_modal
        return dataset_on_modal(args, voices)
    started = time.time()
    build(args.texts, voices, args.output, Local(args.yomi, args.yomi_words),
          lambda message: print(f"[{time.time() - started:7.1f}s] {message}", flush=True))

