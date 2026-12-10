"""Training data: acoustic feature files joined with their annotations (tokens, pitch values, durations)."""
import hashlib
import json
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from .text import PHONE_IDS, SYMBOL_TO_ID, SYMBOLS, VOWELS, annotation_identity

VOWEL_IDS = frozenset(SYMBOL_TO_ID[v] for v in VOWELS)


def continuous_pitch(pitch, voiced, default=0.0, window=5, tolerance=0.45):
    """``(curve, trusted)``: log pitch made continuous by interpolation. Voiced values further than
    ``tolerance`` from the local median are octave errors of the tracker and are not trusted."""
    voiced = voiced > 0.5
    trusted = voiced.clone()
    if int(voiced.sum()) >= 3:
        values = pitch[voiced]
        padded = torch.nn.functional.pad(values[None, None], (window // 2, window // 2), mode="replicate")[0, 0]
        median = padded.unfold(0, window, 1).median(dim=1).values
        trusted[voiced.nonzero().squeeze(1)[(values - median).abs() > tolerance]] = False
    index = trusted.nonzero().squeeze(1)
    if index.numel() == 0:
        return torch.full_like(pitch, default), trusted.float()
    position = torch.arange(pitch.numel())
    right = torch.searchsorted(index, position).clamp(max=index.numel() - 1)
    left = (torch.searchsorted(index, position, right=True) - 1).clamp(min=0)
    a, b = index[left], index[right]
    span = (b - a).clamp(min=1).float()
    weight = ((position - a).float() / span).clamp(0, 1)
    curve = pitch[a] * (1 - weight) + pitch[b] * weight
    return curve, trusted.float()


def feature_root(annotations):
    """The feature files of an annotation folder are in ``features`` next to it."""
    return Path(annotations).parent / "features"


class AnnotatedDataset:
    def __init__(self, manifest, config):
        self.manifest = Path(manifest)
        metadata_path = self.manifest.parent / "annotations.json"
        if not metadata_path.exists():
            raise ValueError(f"{self.manifest} is not an annotation manifest")
        metadata = json.loads(metadata_path.read_text())
        if not metadata.get("complete"):
            raise ValueError("annotation run is incomplete; finish it with --resume before training")
        self.annotation = metadata["fingerprint"]
        self.root = feature_root(self.manifest.parent)
        self.fingerprint = hashlib.sha256(self.manifest.read_bytes()).hexdigest()
        # Split on line feeds only: other Unicode line separators inside a text are part of it.
        self.rows = [json.loads(line) for line in self.manifest.read_text(encoding="utf-8").split("\n") if line.strip()]
        self.config = config
        if not self.rows:
            raise ValueError("empty dataset")
        for row in self.rows:
            if "durations" not in row:
                raise ValueError(f"manifest row without durations: {row.get('id')}")
            if row.get("input") != annotation_identity():
                raise ValueError(f"the tokens of {row.get('id')} are not of layout ja-l1-1 with rule devoice-v2; annotate again")
            if row.get("acoustic") != config.acoustic_fingerprint:
                raise ValueError("acoustic feature settings differ from this configuration")
            if row.get("annotation") != self.annotation:
                raise ValueError("manifest rows come from a different annotation run")
            if len(row["tokens"]) != len(row["durations"]) or len(row["tokens"]) != len(row["stress"]):
                raise ValueError(f"token/duration length mismatch: {row['id']}")
            if sum(row["durations"]) != row["frames"] or min(row["durations"]) < 0:
                raise ValueError(f"durations do not cover the frames exactly: {row['id']}")
            if any(d < 1 for t, d in zip(row["tokens"], row["durations"]) if t in PHONE_IDS):
                raise ValueError(f"phoneme without frames: {row['id']}")
            if not 0 < len(row["tokens"]) <= config.max_tokens or not 0 < row["frames"] <= config.max_frames:
                raise ValueError(f"utterance exceeds model limits: {row['id']}")
            if max(row["tokens"]) >= len(SYMBOLS) or min(row["tokens"]) < 1 or row["speaker"] not in config.voices:
                raise ValueError(f"invalid token or voice: {row['id']}")
        ids = [r["id"] for r in self.rows]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate IDs in manifest")
        self.lengths = [r["frames"] for r in self.rows]
        self._cache = {}

    def __len__(self):
        return len(self.rows)

    def preload(self, indices=None, workers=8):
        """Read the feature files into the cache before training starts."""
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(self.__getitem__, range(len(self)) if indices is None else indices))

    def __getitem__(self, index):
        if index in self._cache:
            return self._cache[index]
        row, c = self.rows[index], self.config
        path = (self.root / row["path"]).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise ValueError("feature file escapes the acoustic root")
        stored = torch.load(path, map_location="cpu", weights_only=True)
        t = row["frames"]
        if stored["mel"].shape != (t, c.n_mels) or stored["prosody"].shape != (t, 3) or stored["wave"].shape != (t * c.hop,):
            raise ValueError(f"feature dimensions differ from the manifest: {path.name}")
        if any(not torch.isfinite(stored[k]).all() for k in ("mel", "prosody", "wave")):
            raise ValueError("non-finite features")
        pitch, trusted = continuous_pitch(stored["prosody"][:, 0], stored["prosody"][:, 1])
        # Vowels are voiced even where the pitch tracker missed them; their pitch stays untrusted.
        vowel = torch.repeat_interleave(torch.tensor([t in VOWEL_IDS for t in row["tokens"]]), torch.tensor(row["durations"]))
        voiced = torch.maximum(stored["prosody"][:, 1], vowel.to(stored["prosody"].dtype))
        item = {
            "tokens": torch.tensor(row["tokens"], dtype=torch.long), "stress": torch.tensor(row["stress"], dtype=torch.long),
            "durations": torch.tensor(row["durations"], dtype=torch.long), "voice": c.voices.index(row["speaker"]),
            "wave": stored["wave"], "mel": stored["mel"],
            "prosody": torch.stack((pitch, voiced, (stored["prosody"][:, 2] - c.energy_mean) / c.energy_scale), dim=-1),
            "pitch_trusted": trusted,
        }
        self._cache[index] = item
        return item


def collate(items, device="cpu"):
    batch = {key: pad_sequence([x[key] for x in items], batch_first=True).to(device)
             for key in ("tokens", "stress", "durations", "mel", "prosody", "pitch_trusted", "wave")}
    batch["token_lengths"] = torch.tensor([x["tokens"].numel() for x in items], device=device)
    batch["frame_lengths"] = torch.tensor([x["mel"].shape[0] for x in items], device=device)
    batch["voices"] = torch.tensor([x["voice"] for x in items], device=device)
    return batch


class BucketSampler:
    """Random batches of similar length under a padded-frame budget. Its state is saved with the run,
    so a resumed run sees the same batches."""

    def __init__(self, lengths, frame_budget, max_batch, seed, pool=256):
        self.lengths, self.frame_budget, self.max_batch, self.pool = lengths, frame_budget, max_batch, pool
        self.generator = torch.Generator().manual_seed(seed)
        self.pending = []

    def next(self):
        if not self.pending:
            indices = sorted(torch.randint(len(self.lengths), (self.pool,), generator=self.generator).tolist(), key=lambda i: self.lengths[i])
            batches, current = [], []
            for index in indices:
                if current and (len(current) == self.max_batch or (len(current) + 1) * self.lengths[index] > self.frame_budget):
                    batches.append(current)
                    current = []
                current.append(index)
            batches.append(current)
            self.pending = [batches[i] for i in torch.randperm(len(batches), generator=self.generator).tolist()]
        return self.pending.pop()

    def state(self):
        return {"generator": self.generator.get_state(), "pending": [list(b) for b in self.pending]}

    def load_state(self, state):
        self.generator.set_state(state["generator"].cpu())
        self.pending = [list(b) for b in state["pending"]]


def split_batch(batch, lengths, frame_budget):
    """``batch`` in parts of utterances next to each other in length, each at most ``frame_budget`` padded frames
    (one part when the budget is None or the batch fits)."""
    if frame_budget is None:
        return [list(batch)]
    parts, current = [], []
    for index in sorted(batch, key=lambda i: lengths[i]):
        if current and (len(current) + 1) * lengths[index] > frame_budget:
            parts.append(current)
            current = []
        current.append(index)
    parts.append(current)
    return parts
