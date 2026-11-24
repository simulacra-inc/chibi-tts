"""The features of the clips of a split, a file a clip.

Text is not read here; tokens and durations are a separate annotation step, so a change of front end or aligner never
makes this step run again. Every clip is journaled, so a stopped run continues.
"""
import hashlib
import json
import math
import os
from pathlib import Path

import torch

from ..audio import extract, trim_edges
from .dataset import append, atomic_json, file_hash, read_jsonl, recover

MIN_FRAMES = 32
PROVENANCE = ("text_id", "origin", "source_license", "teacher_model", "reference_audio")


def prepare(source, output, split, c):
    """The features of the clips of ``source`` (JSONL of id, text, voice_id, audio relative to it, split) in ``output``:
    <split>/ holds one file a clip, <split>.jsonl the accepted clips and <split>.rejected.jsonl the others with reasons."""
    import soundfile as sf
    source, output = Path(source), Path(output)
    manifest, rejects = output / f"{split}.jsonl", output / f"{split}.rejected.jsonl"
    metadata_path = output / f"{split}.preparation.json"
    identity = {"acoustic": c.acoustic_fingerprint, "sources": [{"path": str(source.resolve()), "sha256": file_hash(source)}],
                "speakers": list(c.voices), "admission": {"max_frames": c.max_frames, "min_frames": MIN_FRAMES}}
    if metadata_path.exists() and json.loads(metadata_path.read_text())["identity"] != identity:
        raise ValueError(f"{output} holds {split} features of other clips or settings; prepare into a new folder")
    (output / split).mkdir(parents=True, exist_ok=True)
    atomic_json(output / "features.json", {"fingerprint": c.acoustic_fingerprint, "fields": c.acoustic_config})
    atomic_json(metadata_path, {"identity": identity, "complete": False})
    entries, rejected = recover(manifest), recover(rejects)
    done = {r["id"] for r in entries + rejected}
    with manifest.open("a", encoding="utf-8") as accepted_stream, rejects.open("a", encoding="utf-8") as rejected_stream:
        for row in read_jsonl(source):
            if row["id"] in done:
                continue
            try:
                if row["split"] != split or row["voice_id"] not in c.voices:
                    raise ValueError(f"a clip of split {row['split']} and voice {row['voice_id']}")
                wave, rate = sf.read(source.parent / row["audio"], dtype="float32")
                if rate != c.sample_rate:
                    raise ValueError(f"expected {c.sample_rate} Hz; got {rate}")
                wave = trim_edges(wave, c)
                frames = math.ceil(len(wave) / c.hop)
                if not MIN_FRAMES <= frames <= c.max_frames:
                    raise ValueError("audio duration outside admission limits")
                name = hashlib.sha256(row["id"].encode()).hexdigest() + ".pt"
                sample = extract(wave, c)
                temporary = output / split / (name + ".tmp")
                with temporary.open("wb") as stream:
                    torch.save(sample, stream)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, output / split / name)
            except ValueError as error:
                append(rejected_stream, {"id": row["id"], "reason": f"{type(error).__name__}: {error}"})
                continue
            append(accepted_stream, {"id": row["id"], "path": f"{split}/{name}", "acoustic": c.acoustic_fingerprint,
                                     "text_hash": hashlib.sha256(row["text"].strip().encode()).hexdigest(), "text": row["text"],
                                     "speaker": row["voice_id"], "frames": frames,
                                     "provenance": {k: row[k] for k in PROVENANCE if k in row}})
    accepted, refused = len(recover(manifest)), len(recover(rejects))
    atomic_json(metadata_path, {"identity": identity, "complete": True, "accepted": accepted, "rejected": refused})
    if not accepted:
        raise ValueError(f"no clip of {source} could be used; see {rejects}")
    return accepted, refused
