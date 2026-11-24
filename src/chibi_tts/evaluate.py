"""A model's free-running speech against the teacher's recordings.

    chibi-tts evaluate --model runs/x/model --yomi YOMI --yomi-words WORDS --annotations data/x/annotations --output eval/x

For clips of each split and new sentences, speech is made from the text alone, written as WAVE files beside the
recording, compared with it in length, pitch spread and log-mel distance, and transcribed with an ASR model to count the
phonemes it says otherwise than the text (``--no-asr`` leaves this out). The front end is also checked to give the
annotated tokens again. report.json holds every clip and the means per split and voice.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .data import AnnotatedDataset
from .infer import load, utterance
from .losses import SpectralLoss
from .text import model_input, phoneme_error_rate, read
from .text import reader as yomi_reader

# Sentences in no split: a question, numbers, rare loanword sounds, an accent pair, an exclamation, casual speech and a
# long sentence.
NOVEL_SENTENCES = (
    "駅前の新しいパン屋さんは、朝七時から開いているそうです。",
    "週末の天気はどうなるのか、もう調べてみましたか？",
    "このティーカップは、2400円で買ったお気に入りです。",
    "雨が上がったら、公園で子どもたちに飴を配ろう。",
    "ヴァイオリンとフルートのデュエットが、ホールいっぱいに響いた。",
    "うわっ、もうこんな時間！急がないと間に合わないよ！",
    "ねえ、昨日のドラマの続き、一緒に見ない？",
    "冷蔵庫に残っていた野菜を全部刻んで、大きな鍋でじっくり煮込むと、体の温まるスープができあがります。",
)
SPLITS = ("train", "validation", "test")
PER_VOICE = 4
ASR_MODEL = "large-v3-turbo"
SEMITONES = 12 / np.log(2)
MEASURES = ("generated_per", "reference_per", "duration_ratio", "mel_dtw", "generated_pitch_std", "reference_pitch_std")


def spread(indices, lengths, count):
    """``count`` items spread over the length distribution (deterministic)."""
    ordered = sorted(indices, key=lambda i: (lengths[i], i))
    if len(ordered) <= count:
        return ordered
    return [ordered[int(q * (len(ordered) - 1))] for q in np.linspace(0.1, 0.9, count)]


def dtw_distance(a, b):
    """Mean absolute log-mel difference along the best monotonic path; a, b are [mel, frames]."""
    import librosa
    from scipy.spatial.distance import cdist
    cost = cdist(a.T, b.T, metric="cityblock") / a.shape[0]
    _, path = librosa.sequence.dtw(C=cost)
    return float(cost[path[:, 0], path[:, 1]].mean())


def scaled(wave):
    """A clip that peaks above full scale, scaled down as a whole for a 16-bit file, never hard-clipped."""
    wave = np.asarray(wave, dtype=np.float64)
    peak = float(np.abs(wave).max()) if wave.size else 0.0
    return wave / peak if peak > 1.0 else wave


def pitch_std(prosody, voiced):
    return round(float(SEMITONES * prosody[voiced, 0].std()), 2) if int(voiced.sum()) > 1 else None


def main(argv=None):
    parser = argparse.ArgumentParser(prog="chibi-tts evaluate", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="the checkpoint folder")
    parser.add_argument("--yomi", type=Path, required=True, help="the chibi-yomi checkpoint folder")
    parser.add_argument("--yomi-words", type=Path, required=True, help="chibi-yomi's English word dictionary")
    parser.add_argument("--annotations", type=Path, required=True, help="the folder with train/validation/test.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-asr", action="store_true", help="leave out the transcription, which needs faster-whisper")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    import soundfile as sf
    model = load(args.model, args.device)
    reader = yomi_reader(args.yomi, args.yomi_words, args.device)
    c = model.config
    spectral = SpectralLoss(c.sample_rate)
    audio = args.output / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    datasets = {split: AnnotatedDataset(args.annotations / f"{split}.jsonl", c) for split in SPLITS}
    known = {row["text_hash"] for dataset in datasets.values() for row in dataset.rows}
    jobs = []
    for split, dataset in datasets.items():
        for voice in c.voices:
            chosen = spread([i for i, row in enumerate(dataset.rows) if row["speaker"] == voice], dataset.lengths, PER_VOICE)
            jobs += [{"group": split, "voice": voice, "index": i, "id": dataset.rows[i]["id"], "text": dataset.rows[i]["text"]} for i in chosen]
    for number, text in enumerate(NOVEL_SENTENCES):
        if hashlib.sha256(text.strip().encode()).hexdigest() in known:
            raise ValueError("a new sentence is part of the dataset")
        jobs += [{"group": "novel", "voice": voice, "index": None, "id": f"novel{number:02d}_{voice}", "text": text} for voice in c.voices]

    samples = []
    for job in jobs:
        layer = read(reader, job["text"])
        if layer is None:
            raise ValueError(f"chibi-yomi finds nothing to read in {job['text']!r}")
        symbols, ids, stress = model_input(*layer)
        wave, out = utterance(model, ids, stress, job["voice"])
        sf.write(audio / f"{job['id']}-generated.wav", scaled(wave.numpy()), c.sample_rate, subtype="PCM_16")
        prosody = out["prosody"][0].float().cpu()
        record = {**{k: job[k] for k in ("group", "voice", "id", "text")}, "phonemes": " ".join(symbols),
                  "generated": f"{job['id']}-generated.wav", "generated_pitch_std": pitch_std(prosody, prosody[:, 1] > 0)}
        if job["index"] is not None:
            dataset = datasets[job["group"]]
            row, item = dataset.rows[job["index"]], dataset[job["index"]]
            sf.write(audio / f"{job['id']}-reference.wav", scaled(item["wave"].numpy()), c.sample_rate, subtype="PCM_16")
            with torch.no_grad():
                generated, reference = spectral.log_mel(wave[None])[0].numpy(), spectral.log_mel(item["wave"][None])[0].numpy()
            trusted = (item["prosody"][:, 1] > 0.5) & (item["pitch_trusted"] > 0.5)
            record.update(reference=f"{job['id']}-reference.wav", tokens_match_annotation=list(ids) == row["tokens"],
                          duration_ratio=round(len(wave) / len(item["wave"]), 3), mel_dtw=round(dtw_distance(generated, reference), 4),
                          reference_pitch_std=pitch_std(item["prosody"], trusted))
        samples.append(record)
        print(json.dumps({"synthesized": record["id"]}), flush=True)

    if not args.no_asr:
        from faster_whisper import WhisperModel
        from scipy.signal import resample_poly
        asr = WhisperModel(ASR_MODEL, device="cpu", compute_type="int8", cpu_threads=8)
        for record in samples:
            for kind in ("generated", "reference"):
                if kind in record:
                    wave, rate = sf.read(audio / record[kind], dtype="float32")
                    wave = resample_poly(wave, 2, 3).astype(np.float32)      # 24 kHz to the 16 kHz the ASR model hears
                    segments, _ = asr.transcribe(wave, language="ja", beam_size=5, condition_on_previous_text=False, temperature=0.0)
                    record[f"{kind}_transcript"] = "".join(segment.text.strip() for segment in segments).strip()
                    record[f"{kind}_per"] = round(phoneme_error_rate(reader, record["text"], record[f"{kind}_transcript"]), 4)

    summary = {}
    for group in sorted({s["group"] for s in samples}):
        summary[group] = {}
        for label, voices in (("all", c.voices), *((v, (v,)) for v in c.voices)):
            chosen = [s for s in samples if s["group"] == group and s["voice"] in voices]
            summary[group][label] = {"samples": len(chosen), **{key: (round(float(np.mean(values)), 4) if values else None)
                                                                for key in MEASURES
                                                                for values in [[s[key] for s in chosen if s.get(key) is not None]]}}
    mismatched = [s["id"] for s in samples if s.get("tokens_match_annotation") is False]
    report = {"model": str(args.model), "step": model.card["step"], "asr_model": None if args.no_asr else f"faster-whisper {ASR_MODEL}",
              "front_end_token_mismatches": mismatched, "summary": summary, "samples": samples}
    (args.output / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "front_end_token_mismatches": len(mismatched)}, indent=1))
