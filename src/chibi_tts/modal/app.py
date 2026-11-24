"""The data steps and training on Modal, for ``chibi-tts add-voice --modal``, ``chibi-tts prepare dataset --modal`` and
``chibi-tts train --modal``.

The same steps as on this computer run in a container on Modal, with files in the Volume ``chibi-tts`` under its folder
``chibi-tts/`` (``ROOT``), apart from the files of nyosegawa/chibi-tts-old at the Volume's top. The teacher is the
official Irodori-TTS; the check, features, annotations and training use this package. chibi-yomi's checkpoint is
uploaded to chibi-tts/yomi/<name>-<version> in the Volume, with its English word dictionary. Heavy steps run on L40S
GPUs, the teacher and the check in up to ten at once.
"""
import json
import math
from pathlib import Path
import subprocess
import threading

import modal

from ..config import source
from ..prepare.dataset import Local, read_jsonl

HERE = Path(__file__).resolve().parent
IRODORI_COMMIT = "3822056"
GPU = "L40S"
VOL = Path("/vol")
# This repository's folder in the Volume, as the Volume names it and as a container mounts it.
REMOTE = Path("chibi-tts")
ROOT = VOL / REMOTE
CHUNK = 100

app = modal.App("chibi-tts")
volume = modal.Volume.from_name("chibi-tts", create_if_missing=True)
chibi = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libsndfile1")
    .pip_install("torch==2.10.0", "torchaudio==2.10.0", "numpy<3", "soundfile<1", "scipy<2", "librosa>=0.10.2,<1", "torchfcpe>=0.0.4",
                 "transformers>=4.40,<5", "huggingface-hub>=0.34,<2", "safetensors>=0.4")
    .env({"PYTHONUNBUFFERED": "1", "HF_HOME": "/vol/hf", "CHIBI_TTS_COMMIT": source()["commit"]})
    .add_local_python_source("chibi_tts", "chibi_yomi", ignore=["**/__pycache__"])     # with the corpus, which is not Python
)
irodori = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg")
    .pip_install("uv")
    .run_commands("git clone https://github.com/Aratako/Irodori-TTS /opt/irodori",
                  f"cd /opt/irodori && git checkout {IRODORI_COMMIT} && uv sync --extra cu128 --frozen")
    .env({"HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1"})
    .add_local_file(HERE / "irodori.py", "/opt/tools/irodori.py")
    .add_local_python_source("chibi_tts", "chibi_yomi")
)


def run_irodori(*arguments):
    command = ["/opt/irodori/.venv/bin/python", "/opt/tools/irodori.py", *map(str, arguments)]
    subprocess.run(command, cwd="/opt/irodori", check=True)


# Every function takes a fresh container per call: a call cancelled when its caller is preempted can leave Volume files
# open, and the next call in that container then cannot reload the Volume.
@app.function(image=irodori, volumes={VOL: volume}, gpu=GPU, timeout=1800, single_use_containers=True)
def make_latent(references: list[str], folder: str):
    volume.reload()
    run_irodori("reference", *[a for r in references for a in ("--audio", r)], "--out", folder)
    volume.commit()


@app.function(image=irodori, volumes={VOL: volume}, gpu=GPU, timeout=6 * 3600, max_containers=10, single_use_containers=True)
def speak_chunk(jobs: list[dict], folder: str, index: int):
    """Speak ``jobs`` and move their clips into ``folder``; returns their manifest rows."""
    import shutil
    volume.reload()
    part = Path(folder) / "parts" / f"{index:04d}"
    shutil.rmtree(part, ignore_errors=True)        # what an earlier, stopped call left
    part.mkdir(parents=True)
    (part / "jobs.jsonl").write_text("".join(json.dumps(job, ensure_ascii=False) + "\n" for job in jobs), encoding="utf-8")
    run_irodori("speak", "--jobs", part / "jobs.jsonl", "--out", part)
    rows = read_jsonl(part / "manifest.jsonl")
    for kind in ("wav48", "wav24"):
        (Path(folder) / kind).mkdir(exist_ok=True)
        for row in rows:
            (part / kind / f"{row['id']}.wav").replace(Path(folder) / kind / f"{row['id']}.wav")
    shutil.rmtree(part)
    volume.commit()
    return rows


@app.function(image=chibi, volumes={VOL: volume}, gpu=GPU, timeout=3 * 3600, max_containers=10, single_use_containers=True)
def check_chunk(rows: list[dict], root: str, yomi: str, words: str):
    import soundfile as sf
    from ..prepare.align import PhoneRecognizer
    from ..prepare.teacher import hear, judge
    from ..text import reader as yomi_reader
    volume.reload()
    recognizer = PhoneRecognizer("cuda")
    reader = yomi_reader(yomi, words)
    out = []
    for row in rows:
        wave, rate = sf.read(str(Path(root) / row["audio"]), dtype="float32")
        heard = hear(recognizer, wave, rate)
        out.append({"id": row["id"], "text": row["text"], "heard": " ".join(heard), **judge(reader, row["text"], heard)})
    return out


@app.function(image=chibi, volumes={VOL: volume}, gpu=GPU, cpu=8, memory=32768, timeout=12 * 3600, single_use_containers=True)
def make_features(folder: str, voices: list[str], yomi: str, words: str):
    volume.reload()
    Local(yomi, words, device="cuda").features(Path(folder), voices)
    volume.commit()


def keep_committing(stop):
    """Commit the Volume every five minutes until ``stop`` is set, so a run's states can be fetched."""
    def loop():
        while not stop.wait(300):
            try:
                volume.commit()
            except Exception as error:
                print(f"volume commit failed: {error}", flush=True)
    threading.Thread(target=loop, daemon=True).start()


@app.function(image=chibi, volumes={VOL: volume}, gpu=GPU, cpu=4, memory=24576, timeout=24 * 3600, single_use_containers=True)
def train_run(run: str, annotations: str, config: dict, steps: int, init_from: str, identity: dict, yomi: str, words: str):
    from ..config import Config
    volume.reload()
    stop = threading.Event()
    keep_committing(stop)
    try:
        Local(yomi, words).train(Path(run), Path(annotations), Config.from_dict(config), steps, Path(init_from), identity)
    finally:
        stop.set()
        volume.commit()


class Remote(Local):
    """The steps of ``Local``, each run by a Modal function on files in the Volume."""

    def make_voice(self, references, folder):
        latent = Path(folder) / "official_latent.pt"
        if not latent.exists():
            volume.commit()
            make_latent.remote([str(r) for r in references], str(folder))
            volume.reload()
        return latent

    def speak(self, jobs, voice_files, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        manifest = folder / "manifest.jsonl"
        done = {row["id"] for row in read_jsonl(manifest)} if manifest.exists() else set()
        jobs = [{**job, "latent": str(voice_files[job["voice_id"]])} for job in jobs if job["id"] not in done]
        if jobs:
            size = max(25, math.ceil(len(jobs) / 10)) if len(jobs) > CHUNK else len(jobs)
            chunks = [jobs[i:i + size] for i in range(0, len(jobs), size)]
            self.log(f"teacher: {len(jobs)} clips in {len(chunks)} containers")
            volume.commit()
            results = list(speak_chunk.starmap([(chunk, str(folder), n) for n, chunk in enumerate(chunks)]))
            volume.reload()
            with manifest.open("a", encoding="utf-8") as stream:
                for rows in results:
                    stream.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        return manifest

    def check(self, manifest, output):
        manifest, output = Path(manifest), Path(output)
        if output.exists():
            return output
        rows = read_jsonl(manifest)
        chunks = [rows[i:i + 1000] for i in range(0, len(rows), 1000)]
        self.log(f"check: {len(rows)} clips in {len(chunks)} containers")
        results = check_chunk.starmap([(chunk, str(manifest.parent), str(self.yomi), str(self.words)) for chunk in chunks])
        output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for rows in results for r in rows), encoding="utf-8")
        return output

    def features(self, folder, voices):
        folder = Path(folder)
        if not (folder / "annotations" / "summary.json").exists():
            volume.commit()
            make_features.remote(str(folder), list(voices), str(self.yomi), str(self.words))
            volume.reload()
        return folder / "annotations"

    def train(self, run, annotations, config, steps, init_from, identity):
        volume.commit()
        train_run.remote(str(run), str(annotations), config.to_dict(), steps, str(init_from), identity, str(self.yomi), str(self.words))
        volume.reload()


@app.function(image=chibi, volumes={VOL: volume}, cpu=4, memory=16384, timeout=24 * 3600, single_use_containers=True)
def add_voice_remote(arguments: dict):
    from argparse import Namespace
    from ..voice import add_voice
    volume.reload()
    paths = ("reference", "base", "work", "yomi", "yomi_words")
    args = Namespace(**{key: ([Path(p) for p in value] if key == "reference" else Path(value) if key in paths and value else value)
                        for key, value in arguments.items()})
    try:
        add_voice(args, Remote(args.yomi, args.yomi_words))
    except SystemExit as stop:
        if stop.code not in (0, None):
            raise
    finally:
        volume.commit()


@app.function(image=chibi, volumes={VOL: volume}, cpu=4, memory=16384, timeout=24 * 3600, single_use_containers=True)
def dataset_remote(texts: str, voices: dict, output: str, yomi: str, words: str):
    from ..prepare.dataset import build
    volume.reload()
    try:
        build(texts, voices, output, Remote(yomi, words))
    finally:
        volume.commit()


@app.function(image=chibi, volumes={VOL: volume}, gpu=GPU, cpu=4, memory=24576, timeout=24 * 3600, single_use_containers=True)
def train_command(arguments: list[str], files: dict):
    """``chibi-tts train`` with ``arguments``; ``files`` maps an option (--config, --identity, --recipe) to its JSON."""
    from ..train import main
    volume.reload()
    arguments = continued(arguments)
    if "--resume" not in arguments:
        for option, value in files.items():
            path = Path("/tmp") / (option.strip("-") + ".json")
            path.write_text(json.dumps(value, ensure_ascii=False))
            arguments = [*arguments, option, str(path)]
    stop = threading.Event()
    keep_committing(stop)
    try:
        main(arguments)
    finally:
        stop.set()
        volume.commit()


def continued(arguments):
    """``arguments`` of chibi-tts train, made to continue the run when its output already has a state: Modal restarts a
    preempted call with the same input."""
    last = Path(arguments[arguments.index("--output") + 1]) / "last.pt"
    if "--resume" in arguments or not last.exists():
        return arguments
    kept, values = [], iter(arguments)
    for item in values:
        if item in ("--init-from", "--voices"):
            next(values)
        else:
            kept.append(item)
    return [*kept, "--resume", str(last)]


def download(remote, local):
    """Copy a file of the Volume to ``local`` when it exists; returns whether it did."""
    try:
        data = b"".join(volume.read_file(str(remote)))
    except Exception:
        return False
    Path(local).parent.mkdir(parents=True, exist_ok=True)
    Path(local).write_bytes(data)
    return True


def upload_yomi(folder, words):
    """chibi-yomi's checkpoint and English word dictionary in the Volume; returns their paths there."""
    import hashlib
    card = json.loads((Path(folder) / "config.json").read_text(encoding="utf-8"))
    remote = REMOTE / "yomi" / f"{card['name']}-{card['version']}"
    dictionary = REMOTE / "yomi" / f"words-{hashlib.sha256(Path(words).read_bytes()).hexdigest()[:16]}.tsv"
    with volume.batch_upload(force=True) as batch:
        for file in ("config.json", "model.safetensors"):
            batch.put_file(str(Path(folder) / file), str(remote / file))
        batch.put_file(str(words), str(dictionary))
    return VOL / remote, VOL / dictionary


def add_voice_on_modal(args):
    """Upload the recordings and chibi-yomi, run the steps on Modal, and copy the previews and the checkpoint into
    ``--work``."""
    remote = REMOTE / "work" / args.work.expanduser().name
    uploads = [(path, remote / "reference" / f"source-{n}{path.suffix}") for n, path in enumerate(args.reference)]
    if uploads:
        with volume.batch_upload(force=True) as batch:
            for local, target in uploads:
                batch.put_file(str(local), str(target))
    yomi, words = upload_yomi(args.yomi, args.yomi_words)
    arguments = {**vars(args), "reference": [str(VOL / target) for _, target in uploads], "work": str(VOL / remote),
                 "base": str(ROOT / "bases" / str(args.base)), "yomi": str(yomi), "yomi_words": str(words)}
    arguments.pop("modal")
    with modal.enable_output(), app.run():
        add_voice_remote.remote(arguments)
    work = args.work.expanduser()
    for name in ("reference/preview-0.wav", "reference/preview-1.wav", "model/config.json", "model/model.safetensors"):
        if download(remote / name, work / name):
            print(f"copied {work / name}")


def dataset_on_modal(args, voices):
    """Upload the texts, the recordings and chibi-yomi, and make the dataset in chibi-tts/datasets/<name> of the Volume."""
    remote = REMOTE / "datasets" / args.output.name
    uploads = [(args.texts, remote / "texts.jsonl")]
    sources = {}
    for name, path in voices.items():
        target = remote / "voices" / name / ("official_latent.pt" if path.suffix == ".pt" else f"source{path.suffix}")
        uploads.append((path, target))
        sources[name] = str(VOL / target)
    with volume.batch_upload(force=True) as batch:
        for local, target in uploads:
            batch.put_file(str(local), str(target))
    yomi, words = upload_yomi(args.yomi, args.yomi_words)
    with modal.enable_output(), app.run():
        dataset_remote.remote(str(VOL / remote / "texts.jsonl"), sources, str(VOL / remote), str(yomi), str(words))
    if download(remote / "annotations" / "summary.json", args.output / "annotations" / "summary.json"):
        print(f"the dataset is in the Volume at {remote}; its summary is {args.output / 'annotations' / 'summary.json'}")


PATH_OPTIONS = ("--train", "--validation", "--output", "--resume", "--init-from")
FILE_OPTIONS = ("--config", "--identity", "--recipe")


def volume_arguments(argv):
    """``chibi-tts train`` arguments with their paths in this repository's folder of the Volume (or given under /vol/), and
    the JSON of --config, --identity and --recipe, read here."""
    arguments, files, values = [], {}, iter(argv)
    for item in values:
        option, separator, value = item.partition("=")
        if option in PATH_OPTIONS + FILE_OPTIONS and not separator:
            value = next(values)
        if option == "--modal":
            continue
        if option in FILE_OPTIONS:
            files[option] = json.loads(Path(value).read_text(encoding="utf-8"))
        elif option in PATH_OPTIONS:
            # A path under /vol/ names a file of the Volume as it is, such as the old repository's datasets.
            arguments += [option, value if value.startswith(f"{VOL}/") else str(ROOT / value)]
        else:
            arguments.append(item)
    if not any(a.startswith("--max-seconds") for a in arguments):
        arguments += ["--max-seconds", str(23 * 3600)]
    return [*arguments, "--device", "cuda"], files


def train_on_modal(argv):
    """``chibi-tts train`` on Modal. A run longer than a day stops, and the same command continues it."""
    arguments, files = volume_arguments(argv)
    with modal.enable_output(), app.run():
        train_command.remote(arguments, files)
