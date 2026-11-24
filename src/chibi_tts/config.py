"""The checkpoint's settings, and reading and writing a checkpoint.

A checkpoint is a folder: ``model.safetensors`` (float32, under the names of ``model.py``) and ``config.json``, which
holds ``format``, ``model``, the identity (``name``, ``version``, ``license``, ``source``, ``data``), the training
``step``, what the model reads (``input``) and every field of ``Config``.
"""
from dataclasses import asdict, dataclass, fields
import hashlib
import json
import os
from pathlib import Path
import subprocess

from .text import identity as input_identity

FORMAT = 1
MODEL = "chibi-tts"
REPOSITORY = "https://github.com/simulacra-inc/chibi-tts"
IDENTITY = ("name", "version", "license", "source", "data")


@dataclass(frozen=True)
class Config:
    voices: tuple[str, ...]
    sample_rate: int = 24000
    hop: int = 256
    n_fft: int = 1024
    n_mels: int = 80
    f0_min: float = 50.0
    f0_max: float = 1100.0
    # Silence kept around the speech when features are made (seconds), and the level below the loudest hop that counts
    # as silence.
    edge_lead: float = 0.15
    edge_trail: float = 0.25
    edge_threshold_db: float = 40.0
    channels: int = 192
    heads: int = 4
    feedforward: int = 640
    kernel: int = 7
    encoder_layers: int = 4
    prosody_layers: int = 2
    acoustic_layers: int = 5
    dropout: float = 0.1
    predictor_channels: int = 128
    synth_fft: int = 512
    synth_hop: int = 128
    noise_fft: int = 256
    noise_hop: int = 64
    cep_causal: int = 80
    cep_anti: int = 16
    noise_cep: int = 32
    harmonic_limit: float = 0.47
    # Radians of phase noise in the harmonic filter per voice, at synthesis only. It ramps in from phase_noise_start to
    # phase_noise_full Hz and is smoothed over phase_noise_smooth steps.
    phase_noise: tuple[float, ...] = ()
    phase_noise_start: float = 500.0
    phase_noise_full: float = 2000.0
    phase_noise_smooth: int = 2
    max_tokens: int = 512
    max_frames: int = 3000
    mel_mean: float = -5.0
    mel_scale: float = 5.0
    energy_mean: float = -4.0
    energy_scale: float = 2.0
    pitch_reference_hz: float = 200.0

    def __post_init__(self):
        object.__setattr__(self, "voices", tuple(self.voices))
        object.__setattr__(self, "phase_noise", tuple(float(v) for v in self.phase_noise) or (0.0,) * len(self.voices))
        if not self.voices or len(set(self.voices)) != len(self.voices):
            raise ValueError("voice names must be unique and there must be one")
        if self.channels % self.heads or (self.channels // self.heads) % 2:
            raise ValueError("channels must be divisible by heads with an even head width")
        for fft, hop in ((self.synth_fft, self.synth_hop), (self.noise_fft, self.noise_hop)):
            if fft != 4 * hop or self.hop % hop:
                raise ValueError("synthesis windows need 4x overlap and a hop dividing the acoustic hop")
        if self.cep_causal + self.cep_anti >= self.synth_fft // 2 or self.noise_cep >= self.noise_fft // 2:
            raise ValueError("cepstrum orders must be well below half the synthesis FFT size")
        if min(self.encoder_layers, self.prosody_layers, self.acoustic_layers, self.kernel) < 1 or not self.kernel % 2:
            raise ValueError("layer counts must be positive and the kernel odd")
        if min(self.mel_scale, self.energy_scale) <= 0 or not 0 < self.harmonic_limit < 0.5:
            raise ValueError("invalid normalization scale or harmonic limit")
        if len(self.phase_noise) != len(self.voices) or min(self.phase_noise) < 0:
            raise ValueError("phase_noise needs one non-negative value per voice")
        if not 0 <= self.phase_noise_start < self.phase_noise_full or self.phase_noise_smooth < 0:
            raise ValueError("phase noise needs 0 <= start < full and a non-negative smoothing")

    def to_dict(self):
        value = asdict(self)
        return {**value, "voices": list(self.voices), "phase_noise": list(self.phase_noise)}

    @classmethod
    def from_dict(cls, value):
        """Every field must be given: nothing is filled in from a default."""
        names = {f.name for f in fields(cls)}
        missing, extra = names - set(value), set(value) - names
        if missing or extra:
            raise ValueError(f"configuration fields missing {sorted(missing)}, unknown {sorted(extra)}")
        return cls(**value)

    @property
    def acoustic_config(self):
        """The settings that determine stored waveforms, mels and prosody; features record their digest."""
        keys = ("sample_rate", "hop", "n_fft", "n_mels", "f0_min", "f0_max", "edge_lead", "edge_trail", "edge_threshold_db")
        return {**{key: getattr(self, key) for key in keys}, "feature_version": 3, "f0_estimator": "fcpe",
                "pitch_reference_hz": 200, "log_floor": 1e-5}

    @property
    def acoustic_fingerprint(self):
        return digest(self.acoustic_config)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def source():
    """This repository and the commit of the code running now. On Modal, where there is no Git checkout, the commit
    comes from ``CHIBI_TTS_COMMIT``."""
    commit = os.environ.get("CHIBI_TTS_COMMIT")
    if commit is None:
        here = Path(__file__).resolve().parent

        def run(*arguments):
            return subprocess.run(["git", *arguments], cwd=here, capture_output=True, text=True, check=True).stdout.strip()
        try:
            commit = run("rev-parse", "HEAD") + ("+modified" if run("status", "--porcelain", "--", ".") else "")
        except (OSError, subprocess.CalledProcessError) as error:
            raise RuntimeError("cannot tell the commit of chibi-tts: run it from its Git checkout or set CHIBI_TTS_COMMIT") from error
    return {"repository": REPOSITORY, "commit": commit}


def check_identity(identity):
    missing = [key for key in IDENTITY if not identity.get(key)]
    if missing:
        raise ValueError(f"a checkpoint needs {', '.join(missing)}")
    if not isinstance(identity["data"], list) or not all(isinstance(d, dict) for d in identity["data"]):
        raise ValueError("data is a list of credits, one object each")


def save(folder, model, identity, step):
    """Write ``model`` as a checkpoint folder. ``identity`` holds name, version, license, source and data."""
    from safetensors.torch import save_file
    check_identity(identity)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    weights = {name: tensor.detach().float().cpu().contiguous() for name, tensor in model.state_dict().items()}
    temporary = folder / "model.safetensors.tmp"
    save_file(weights, str(temporary))
    os.replace(temporary, folder / "model.safetensors")
    card = {"format": FORMAT, "model": MODEL, **{key: identity[key] for key in IDENTITY}, "step": int(step),
            "input": input_identity(), **model.config.to_dict()}
    temporary = folder / "config.json.tmp"
    temporary.write_text(json.dumps(card, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    os.replace(temporary, folder / "config.json")


def read(folder):
    """``(config, card)`` of a checkpoint folder: ``card`` is config.json without the fields of ``Config``."""
    path = Path(folder) / "config.json"
    card = json.loads(path.read_text(encoding="utf-8"))
    if card.get("format") != FORMAT or card.get("model") != MODEL:
        raise ValueError(f"{path} is not a {MODEL} checkpoint of format {FORMAT}")
    if card.get("input") != input_identity():
        raise ValueError(f"{path} reads {card.get('input')}, not {input_identity()}")
    check_identity(card)
    names = {f.name for f in fields(Config)}
    unknown = set(card) - names - {"format", "model", "step", "input", *IDENTITY}
    if unknown:
        raise ValueError(f"{path} has keys this version does not know: {sorted(unknown)}")
    config = Config.from_dict({key: value for key, value in card.items() if key in names})
    return config, {key: value for key, value in card.items() if key not in names}


def load(folder):
    """``(config, card, weights)`` of a checkpoint folder."""
    from safetensors.torch import load_file
    config, card = read(folder)
    return config, card, load_file(str(Path(folder) / "model.safetensors"))
