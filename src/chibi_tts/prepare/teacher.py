"""The teacher and its check.

On this computer Irodori-TTS speaks the texts, run by speech.cpp (https://github.com/nyosegawa/speech.cpp) on the GPU
(Metal on a Mac, Vulkan on Linux); the model is fetched the first time it is used. On Modal the official Irodori-TTS
speaks them (modal/irodori.py). On a computer without a GPU, irodori-cpu
(https://github.com/nyosegawa/irodori-cpu) runs Irodori-TTS v5-Small-MF at 4 steps on the CPU instead, and fetches
the model and makes the voice files itself, so speech.cpp is not needed there; it answers as speech.cpp's worker does.
A voice file of either teacher holds the recording's latent of the codec the two models share, so either one reads it.

The check: the phoneme recogniser of the annotation step hears each clip without its text, and its phonemes are compared
with chibi-yomi's reading of the text (devoiced vowels count as plain ones). A clip fails when more than ``MAX_PER`` of
the phonemes differ, or when two or more phonemes in a row are missing: the teacher often drops the first word of a
short sentence, which is too few phonemes for the error rate.
"""
import base64
import json
from pathlib import Path
import shutil
import subprocess

from ..text import PHONE_SET, reading

TEACHER = "irodori-tts"            # Irodori-TTS v4.1-Small, the model the published voices were made with
CPU_TEACHER = "irodori-tts-v5-mf:f16"     # Irodori-TTS v5-Small-MF, which samples in 4 steps instead of 40
# On 158 sentences in one voice (2026-12-11) the check failed 5 clips at 4 steps and 4 at 8, mostly the same ones and
# mostly other readings of the text (鈴の音 as すずのね); 8 steps took 1.3 times as long.
CPU_STEPS = 4
# irodori-cpu's precisions of the DiT and the codec. On 20 sentences on a 4-vCPU AMD EPYC 9B45 capped at 1.5 CPUs
# (irodori-cpu's README, 2026-12-13) int8 spoke 5.5 seconds a second and f32 2.0, with a CER of 1.24% against 1.74%.
PRECISIONS = ("f32", "bf16", "int8")
TEACHERS = ("speech.cpp", "irodori-cpu")
PEAK = 0.95
INSTALL = ("chibi-tts runs the teacher with speech.cpp, which is not installed. Install it with\n"
           "  curl -fsSL https://raw.githubusercontent.com/nyosegawa/speech.cpp/main/install.sh | sh\n"
           "or run the steps on Modal with --modal.")
INSTALL_CPU = ("--teacher irodori-cpu runs the command irodori-cpu, which is not on PATH. Install it with\n"
               "  curl -fsSL https://raw.githubusercontent.com/nyosegawa/irodori-cpu/main/install.sh | sh")


def speech():
    command = shutil.which("speech")
    if command is None:
        raise SystemExit(INSTALL)
    return command


def irodori_cpu():
    command = shutil.which("irodori-cpu")
    if command is None:
        raise SystemExit(INSTALL_CPU)
    return command


def worker_command(teacher, voice_options, threads=None, precision="f32"):
    """``(command, name)``: the worker process of ``teacher`` and the name the manifest records for its clips."""
    if teacher == "speech.cpp":
        return [speech(), "worker", TEACHER, *voice_options], f"speech.cpp {TEACHER}"
    if teacher != "irodori-cpu":
        raise ValueError(f"the teachers are {', '.join(TEACHERS)}, not {teacher}")
    program = irodori_cpu()
    pulled = subprocess.run([program, "pull", CPU_TEACHER], check=True, stdout=subprocess.PIPE, text=True).stdout.strip().splitlines()
    command = [program, "worker", pulled[-1], "--steps", str(CPU_STEPS), "--precision", precision, *voice_options]
    if threads:
        command += ["--threads", str(threads)]
    return command, f"irodori-cpu {CPU_TEACHER} {CPU_STEPS} steps {precision}"


class Worker:
    """A worker process (``speech worker`` or ``irodori-cpu worker``), which keeps a model loaded and answers
    JSON Lines."""

    def __init__(self, command):
        self.name = Path(command[0]).name
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        text=True, encoding="utf-8", bufsize=1)
        ready = self._read()
        if ready["type"] != "ready":
            raise RuntimeError(f"{' '.join(map(str, command[:3]))} did not start: {ready.get('error')}")
        self.sample_rate = ready["model"].get("sample_rate")
        self.count = 0

    def _read(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"{self.name} worker stopped (exit {self.process.wait()})")
        return json.loads(line)

    def _send(self, message):
        self.process.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")

    def request(self, message):
        """``(samples, end)``: the audio the request sent back, as float32, and its terminal message."""
        import numpy as np
        self.count += 1
        identifier = str(self.count)
        self._send({**message, "id": identifier})
        self.process.stdin.flush()
        pcm = []
        while True:
            answer = self._read()
            if answer.get("id") != identifier:
                continue
            if answer["type"] == "chunk":
                pcm.append(base64.b64decode(answer["pcm"]))
            elif answer["type"] == "end":
                return np.frombuffer(b"".join(pcm), dtype="<i2").astype(np.float32) / 32768, answer
            elif answer["type"] in ("error", "cancelled"):
                raise RuntimeError(f"{self.name} worker: {answer.get('error', answer['type'])}")

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            # A request stopped by Ctrl-C is still being answered: unread, its audio fills the pipe and the worker
            # waits on it while this waits on the worker.
            for _ in self.process.stdout:
                pass
            self.process.wait()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def make_voice(references, output, teacher="speech.cpp"):
    """The teacher's voice file from one or more recordings of the voice."""
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    if teacher == "irodori-cpu":
        # The model the teacher runs gives the codec's encoder, so no second file is fetched for it.
        command = [irodori_cpu(), "voice", "--model", CPU_TEACHER]
    else:
        command = [speech(), "voice", TEACHER]
    subprocess.run([*command, *map(str, references), str(output)], check=True)


def to_24k(samples, rate):
    import numpy as np
    import torch
    import torchaudio
    audio = torchaudio.functional.resample(torch.from_numpy(samples)[None], rate, 24000)[0].numpy()
    peak = float(np.abs(audio).max())
    return audio * (PEAK / peak) if peak > 0 else audio


def speak(jobs, voice_files, folder, log=print, teacher="speech.cpp", threads=None, precision="f32"):
    """Speak ``jobs`` (rows of ``teacher_jobs``) into ``folder`` with ``teacher`` (one of ``TEACHERS``; ``threads``
    and ``precision`` for irodori-cpu): wav48/ as the teacher gave it, wav24/ for training and manifest.jsonl, one row
    per clip. Clips already in the manifest are kept."""
    import soundfile as sf
    folder = Path(folder)
    (folder / "wav48").mkdir(parents=True, exist_ok=True)
    (folder / "wav24").mkdir(parents=True, exist_ok=True)
    manifest = folder / "manifest.jsonl"
    done = {json.loads(line)["id"] for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()} if manifest.exists() else set()
    jobs = [job for job in jobs if job["id"] not in done]
    if not jobs:
        return manifest
    voices = sorted({job["voice_id"] for job in jobs})
    command, name = worker_command(teacher, [a for v in voices for a in ("--add-voice", f"{v}={voice_files[v]}")], threads, precision)
    with Worker(command) as worker, \
            manifest.open("a", encoding="utf-8") as stream:
        for number, job in enumerate(jobs, 1):
            samples, end = worker.request({"type": "synthesize", "text": job["text"], "voice": job["voice_id"], "seed": job["seed"]})
            sf.write(folder / "wav48" / f"{job['id']}.wav", samples, worker.sample_rate, subtype="PCM_16")
            audio = to_24k(samples, worker.sample_rate)
            sf.write(folder / "wav24" / f"{job['id']}.wav", audio, 24000, subtype="PCM_16")
            row = {**{k: v for k, v in job.items() if k != "voices"}, "audio": f"wav24/{job['id']}.wav",
                   "teacher_model": name, "seconds": round(len(audio) / 24000, 3), "stop": end["stop"]}
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            if number % 25 == 0 or number == len(jobs):
                log(f"teacher: {number}/{len(jobs)} clips")
    return manifest


MAX_PER = 0.15
MAX_MISSING = 1
FOLD = {"A": "a", "I": "i", "U": "u", "E": "e", "O": "o"}


def hear(recognizer, wave, sample_rate):
    """The phonemes the recogniser hears in ``wave``, by greedy CTC decoding."""
    inverse = {index: symbol for symbol, index in recognizer.vocabulary.items()}
    heard, last = [], None
    for index in recognizer.log_probs(wave, sample_rate).argmax(-1):
        if index != last and index != recognizer.blank:
            symbol = inverse.get(int(index))
            if symbol in PHONE_SET:
                heard.append(FOLD.get(symbol, symbol))
        last = index
    return heard


def compare(truth, heard):
    """``(edits per phoneme of truth, the longest run of truth phonemes missing from heard)``."""
    n, m = len(truth), len(heard)
    cost = [[i + j if i == 0 or j == 0 else 0 for j in range(m + 1)] for i in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i][j] = min(cost[i - 1][j] + 1, cost[i][j - 1] + 1, cost[i - 1][j - 1] + (truth[i - 1] != heard[j - 1]))
    i, j, run, longest = n, m, 0, 0
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (truth[i - 1] != heard[j - 1]):
            i, j, run = i - 1, j - 1, 0
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            i, run = i - 1, run + 1
            longest = max(longest, run)
        else:
            j -= 1
    return cost[n][m] / max(n, 1), longest


def judge(reader, text, heard):
    per, missing = compare(reading(reader, text), heard)
    return {"per": round(per, 4), "missing": missing, "ok": per <= MAX_PER and missing <= MAX_MISSING}


def check(manifest, output, recognizer, reader, log=print):
    """Judge every clip of ``manifest`` into ``output`` (JSONL: id, text, heard, per, missing, ok)."""
    import soundfile as sf
    manifest, output = Path(manifest), Path(output)
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    done = {json.loads(line)["id"] for line in output.read_text(encoding="utf-8").splitlines() if line.strip()} if output.exists() else set()
    rows = [row for row in rows if row["id"] not in done]
    with output.open("a", encoding="utf-8") as stream:
        for number, row in enumerate(rows, 1):
            wave, rate = sf.read(manifest.parent / row["audio"], dtype="float32")
            heard = hear(recognizer, wave, rate)
            result = {"id": row["id"], "text": row["text"], "heard": " ".join(heard), **judge(reader, row["text"], heard)}
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            if number % 100 == 0 or number == len(rows):
                stream.flush()
                log(f"check: {number}/{len(rows)} clips")
    return output
