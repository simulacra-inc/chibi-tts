"""Small models, layer 1 written by hand, and a stand-in for chibi-yomi. No recordings or networks are needed."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from chibi_yomi import NothingToRead
import torch

from chibi_tts.config import Config
from chibi_tts.text import SYMBOL_TO_ID, annotation_identity

MORA_ENDS = ("a", "i", "u", "e", "o", "N", "cl")


def small_config(voices=("yamato", "mio"), **changes):
    return Config(voices=voices, channels=32, heads=2, feedforward=64, kernel=3, encoder_layers=1, prosody_layers=1,
                  acoustic_layers=1, predictor_channels=16, cep_causal=12, cep_anti=4, noise_cep=8, max_frames=400, **changes)


def layer1(spec):
    """"k:1 i:1 # t:3 a:3 _" -> layer 1 with <bos> and <eos>: # is <sp>, other marks stand for themselves."""
    symbols, pitch = ["<bos>"], [0]
    for item in spec.split():
        name, _, value = item.partition(":")
        symbols.append("<sp>" if name == "#" else name)
        pitch.append(int(value or 0))
    return tuple(symbols + ["<eos>"]), tuple(pitch + [0])


# 赤い花。 in layer 1 after devoicing: phonemes with their pitch, an accent phrase boundary and the final pause.
SYMBOLS = ("<bos>", "a", "k", "a", "i", "<sp>", "h", "a", "n", "a", "_", "<eos>")
STRESS = (0, 1, 2, 2, 2, 0, 1, 1, 2, 2, 0, 0)


@dataclass(frozen=True)
class Reading:
    symbols: tuple
    pitch: tuple


class Reader:
    """Reads a sentence as one low mora per kana or letter, the way chibi-yomi's ``Reader.read`` answers."""

    def __init__(self):
        self.read_texts = []

    def read(self, text):
        self.read_texts.append(text)
        sounds = [c for c in text if c.isalnum()]
        if not sounds:
            raise NothingToRead("nothing to read")
        symbols, pitch = ["<bos>"], [0]
        for n, _ in enumerate(sounds):
            symbols += ["k", "a"]
            pitch += [1 if n == 0 else 2] * 2
        end = "?" if text.rstrip().endswith(("?", "？")) else "_"
        return Reading(tuple(symbols + [end, "<eos>"]), tuple(pitch + [0, 0]))


def sample(c, voice=0, durations=(3, 4, 5, 4, 9, 0, 4, 10, 5, 4, 0, 6)):
    frames = sum(durations)
    time = torch.arange(frames * c.hop) / c.sample_rate
    pitch = 0.2 * torch.sin(torch.linspace(0, 3, frames)) - (0.6 if voice else 0.0)
    voiced = torch.ones(frames)
    voiced[:durations[0]] = 0
    voiced[-durations[-1]:] = 0
    return {"tokens": torch.tensor([SYMBOL_TO_ID[s] for s in SYMBOLS]), "stress": torch.tensor(STRESS),
            "durations": torch.tensor(durations), "voice": voice,
            "wave": 0.1 * torch.sin(2 * torch.pi * (120 if voice else 210) * time), "mel": torch.randn(frames, c.n_mels) - 5,
            "prosody": torch.stack((pitch, voiced, torch.zeros(frames)), dim=-1), "pitch_trusted": voiced.clone()}


def write_annotations(root, c, split, count=4, complete=True, annotation="test-annotation", edit=None):
    """Feature files plus an annotation manifest shaped like the pipeline's."""
    root = Path(root)
    features, annotations = root / "features", root / "annotations"
    (features / split).mkdir(parents=True, exist_ok=True)
    annotations.mkdir(exist_ok=True)
    rows = []
    for i in range(count):
        item = sample(c, voice=i % 2, durations=(3 + i, 4, 5, 4, 9, i % 2, 4, 10, 5, 4, 0, 6))
        text = f"赤い花 {split} {i // 2}。"
        path = f"{split}/{split}{i}.pt"
        torch.save({"wave": item["wave"], "mel": item["mel"],
                    "prosody": torch.stack((item["prosody"][:, 0] * item["prosody"][:, 1], item["prosody"][:, 1],
                                            torch.full((item["mel"].shape[0],), -3.0)), dim=-1)}, features / path)
        row = {"id": f"{split}{i}", "split": split, "speaker": c.voices[i % 2], "text": text,
               "text_hash": hashlib.sha256(text.encode()).hexdigest(), "path": path, "frames": int(item["mel"].shape[0]),
               "symbols": " ".join(SYMBOLS), "tokens": item["tokens"].tolist(), "stress": item["stress"].tolist(),
               "durations": item["durations"].tolist(), "unknown": [], "qc": {}, "acoustic": c.acoustic_fingerprint,
               "input": annotation_identity(), "annotation": annotation}
        if edit:
            edit(row)
        rows.append(row)
    (annotations / (split + ".jsonl")).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (annotations / "annotations.json").write_text(json.dumps({"fingerprint": annotation, "complete": complete,
                                                              "acoustic_root": str(features.resolve())}))
    return annotations / (split + ".jsonl")
