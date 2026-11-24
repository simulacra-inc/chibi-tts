"""Annotations of prepared clips: tokens, pitch values and durations from forced alignment.

The texts are read by chibi-yomi (layer 1, devoiced by rule). Writes annotations.json (identity and completion),
phonemes.jsonl (the reading of each text), raw/ (a journal of alignments, so a stopped run continues), <split>.jsonl
(accepted clips) and <split>.rejected.jsonl (rejected clips with reasons). A change of front end, aligner, settings or
inputs changes the identity, and then the annotations need a new folder.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch

from .align import ALIGNER_MODEL, AlignmentSettings, PhoneRecognizer, align_utterance
from ..config import digest
from .dataset import append, atomic_json, file_hash, recover
from ..text import annotation_identity, model_input, read

# 5: the texts are read by chibi-yomi instead of Haqumei.
ANNOTATION_VERSION = 5
SPLITS = ("train", "validation", "test")
# A clip is rejected beyond these: a weak alignment, a misread word (weak phonemes in a row), low confidence, a phoneme
# too long, vowels the pitch tracker hears unvoiced, or a speaking rate no one speaks at.
LIMITS = {"max_weak_phone_fraction": 0.25, "max_weak_run": 2, "min_token_probability": 0.5, "max_phone_frames": 70,
          "min_vowel_voiced": 0.5, "min_phones_per_second": 4.0, "max_phones_per_second": 30.0}


def load_acoustic_rows(features, split, config):
    metadata = features / (split + ".preparation.json")
    if not metadata.exists() or not json.loads(metadata.read_text()).get("complete"):
        raise ValueError(f"acoustic preparation for {split} is missing or incomplete")
    rows = [json.loads(line) for line in (features / (split + ".jsonl")).read_text(encoding="utf-8").split("\n") if line.strip()]
    for row in rows:
        if row.get("acoustic") != config.acoustic_fingerprint:
            raise ValueError("the features were prepared with other acoustic settings")
        if row["speaker"] not in config.voices:
            raise ValueError(f"unknown voice {row['speaker']!r}")
    return rows


def text_key(text):
    return hashlib.sha256(text.strip().encode()).hexdigest()


def front_end(reader, words):
    """What read the texts: a record in the annotations' identity."""
    card = reader.config
    return {"model": card["model"], "name": card["name"], "version": card["version"], "config": digest(card), "words": file_hash(words)}


def phonemize_texts(rows, cache, reader, log=print):
    """{text hash: (symbols, ids, stress)} of every text, or the reason it could not be read; journaled in ``cache``."""
    known = {}
    for record in recover(cache):
        known[record["text_hash"]] = record.get("error") or model_input(record["symbols"], record["stress"])
    todo = {}
    for row in rows:
        if row["text_hash"] != text_key(row["text"]):
            raise ValueError(f"text hash mismatch for {row['id']}")
        if row["text_hash"] not in known:
            todo[row["text_hash"]] = row["text"]
    if todo:
        log(f"reading {len(todo)} distinct texts")
        with cache.open("a", encoding="utf-8") as stream:
            for count, (key, text) in enumerate(todo.items(), 1):
                try:
                    layer = read(reader, text)
                    if layer is None:
                        raise ValueError("nothing to read")
                    known[key] = model_input(*layer)
                    record = {"text_hash": key, "symbols": list(layer[0]), "stress": list(layer[1])}
                except ValueError as error:
                    known[key] = f"unreadable: {error}"
                    record = {"text_hash": key, "error": known[key]}
                append(stream, record, sync=count == len(todo))
                if count % 1000 == 0:
                    log(f"read {count}/{len(todo)}")
    return known


def gate(qc, limits=LIMITS):
    reasons = []
    if qc["weak_phone_fraction"] > limits["max_weak_phone_fraction"]:
        reasons.append("weak_alignment")
    if qc["weak_run"] > limits["max_weak_run"]:
        reasons.append("misread_word")
    if qc["token_probability_mean"] < limits["min_token_probability"]:
        reasons.append("low_confidence")
    if qc["max_phone_frames"] > limits["max_phone_frames"]:
        reasons.append("overlong_phone")
    if qc["vowel_voiced"] is not None and qc["vowel_voiced"] < limits["min_vowel_voiced"]:
        reasons.append("vowels_not_voiced")
    if not limits["min_phones_per_second"] <= qc["phones_per_second"] <= limits["max_phones_per_second"]:
        reasons.append("implausible_rate")
    return reasons


def align_split(features, rows, phonemes, recognizer, config, settings, journal, log):
    """Alignments of one split, journaled per clip: {id: record}. Clips whose text could not be read are not aligned."""
    done = {record["id"]: record for record in recover(journal)}
    pending = [row for row in rows if row["id"] not in done and not isinstance(phonemes[row["text_hash"]], str)]
    log(f"aligning {journal.stem}: {len(pending)} pending, {len(done)} done")
    with journal.open("a", encoding="utf-8") as stream:
        for count, row in enumerate(pending, 1):
            item = torch.load(features / row["path"], map_location="cpu", weights_only=True)
            try:
                if item["mel"].shape[0] != row["frames"]:
                    raise ValueError("frame count differs from the manifest")
                durations, qc = align_utterance(recognizer, phonemes[row["text_hash"]][0], item["wave"].numpy(),
                                                item["prosody"][:, 1].numpy(), config, settings)
                record = {"id": row["id"], "ok": True, "durations": durations, "qc": qc}
            except (ValueError, RuntimeError) as error:
                record = {"id": row["id"], "ok": False, "reason": f"{type(error).__name__}: {error}"}
            append(stream, record, sync=count % 200 == 0 or count == len(pending))
            done[row["id"]] = record
            if count % 500 == 0:
                log(f"aligned {journal.stem} {count}/{len(pending)}")
    return done


def annotate(features, output, config, reader, words, device, log=print):
    """Annotate the prepared clips of ``features`` into ``output``; returns the summary. ``reader`` is chibi-yomi's,
    with the English word dictionary ``words``."""
    features, output = Path(features), Path(output)
    settings = AlignmentSettings()
    rows = {split: load_acoustic_rows(features, split, config) for split in SPLITS}
    recognizer = PhoneRecognizer(device)
    identity = {
        "annotation_version": ANNOTATION_VERSION, "acoustic": config.acoustic_fingerprint, "input": annotation_identity(),
        "front_end": front_end(reader, words), "aligner": {"model": ALIGNER_MODEL, "revision": recognizer.revision},
        "alignment": settings.to_dict(), "limits": LIMITS, "dataset_revision": features.resolve().parent.name,
        "sources": {split: file_hash(features / (split + ".jsonl")) for split in SPLITS},
    }
    fingerprint = digest(identity)
    output.mkdir(parents=True, exist_ok=True)
    metadata_path = output / "annotations.json"
    if metadata_path.exists() and json.loads(metadata_path.read_text())["identity"] != identity:
        raise ValueError(f"{output} holds annotations of another front end, aligner, settings or inputs; annotate into a new folder")
    atomic_json(metadata_path, {"identity": identity, "fingerprint": fingerprint, "complete": False})
    (output / "raw").mkdir(exist_ok=True)
    phonemes = phonemize_texts([row for split in SPLITS for row in rows[split]], output / "phonemes.jsonl", reader, log=log)
    hashes = {split: {row["text_hash"] for row in rows[split]} for split in SPLITS}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            if hashes[a] & hashes[b]:
                raise ValueError(f"the same sentence is in both {a} and {b}")
    raw = {split: align_split(features, rows[split], phonemes, recognizer, config, settings, output / "raw" / (split + ".jsonl"), log)
           for split in SPLITS}
    summary = {}
    for split in SPLITS:
        accepted, rejected = [], []
        for row in rows[split]:
            result = phonemes[row["text_hash"]]
            reasons = [result] if isinstance(result, str) else []
            record = raw[split].get(row["id"])
            if record is not None and not record["ok"]:
                reasons = [record["reason"]]
            elif record is not None:
                reasons = gate(record["qc"])
            if reasons:
                rejected.append({"id": row["id"], "speaker": row["speaker"], "text": row["text"], "reasons": reasons})
                continue
            symbols, ids, stress = result
            if sum(record["durations"]) != row["frames"] or len(record["durations"]) != len(ids):
                raise RuntimeError(f"durations of {row['id']} do not match its frames and tokens")
            accepted.append({"id": row["id"], "split": split, "speaker": row["speaker"], "text": row["text"], "text_hash": row["text_hash"],
                             "path": row["path"], "frames": row["frames"], "symbols": " ".join(symbols), "tokens": list(ids),
                             "stress": list(stress), "durations": record["durations"], "qc": record["qc"],
                             "provenance": {**row.get("provenance", {}), "dataset_revision": identity["dataset_revision"]},
                             "acoustic": config.acoustic_fingerprint, "input": annotation_identity(), "annotation": fingerprint})
        for name, payload in ((split + ".jsonl", accepted), (split + ".rejected.jsonl", rejected)):
            temporary = output / (name + ".tmp")
            temporary.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in payload), encoding="utf-8")
            temporary.replace(output / name)
        summary[split] = {"accepted": len(accepted), "rejected": len(rejected),
                          "accepted_by_voice": {voice: sum(r["speaker"] == voice for r in accepted) for voice in config.voices},
                          "rejection_reasons": dict(Counter(reason.split(":")[0] for r in rejected for reason in r["reasons"]))}
    atomic_json(output / "summary.json", {"splits": summary})
    atomic_json(metadata_path, {"identity": identity, "fingerprint": fingerprint, "complete": True,
                                "counts": {split: summary[split]["accepted"] for split in SPLITS}})
    log(json.dumps(summary, ensure_ascii=False))
    return summary
