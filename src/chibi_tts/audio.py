"""The model's audio processing: the features of a clip (waveform, log-mel, pitch, voicing and energy), with the
silence around the speech cut to fixed margins."""
import math

import numpy as np
import torch


_FCPE = None


def fcpe_f0(wave, frames, c):
    """F0 per frame from FCPE, 0 where unvoiced."""
    global _FCPE
    import librosa
    import torchfcpe
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if _FCPE is None:
        _FCPE = torchfcpe.spawn_bundled_infer_model(device=device)
    audio = librosa.resample(wave.astype(np.float32), orig_sr=c.sample_rate, target_sr=16000)
    audio = audio / max(1.0, float(np.abs(audio).max()))
    with torch.no_grad():
        f0 = _FCPE.infer(torch.from_numpy(audio)[None, :, None].to(device), sr=16000, decoder_mode="local_argmax",
                         threshold=0.006, f0_min=c.f0_min, f0_max=c.f0_max, interp_uv=False,
                         output_interp_target_length=frames)
    f0 = f0.reshape(-1).float().cpu().numpy()[:frames]
    return np.where(np.isfinite(f0) & (f0 > 0), f0, 0.0)


def trim_edges(wave, config):
    """``wave`` with the silence before and after the speech cut down to ``edge_lead`` and ``edge_trail``."""
    c = config
    hops = len(wave) // c.hop
    if hops < 1:
        return wave
    rms = np.sqrt(np.mean(np.square(wave[:hops * c.hop].reshape(hops, c.hop), dtype=np.float64), axis=1))
    level = 20 * np.log10(np.maximum(rms, 1e-10))
    loud = np.nonzero(level > level.max() - c.edge_threshold_db)[0]
    start = max(0, int(loud[0]) * c.hop - round(c.edge_lead * c.sample_rate))
    end = min(len(wave), (int(loud[-1]) + 1) * c.hop + round(c.edge_trail * c.sample_rate))
    return wave[start:end]


def extract(wave, config):
    import librosa
    c = config
    if wave.ndim != 1 or not np.isfinite(wave).all() or not wave.size:
        raise ValueError("expected finite mono audio")
    frames = math.ceil(len(wave)/c.hop)
    if frames < 1:
        raise ValueError("empty audio")
    if np.max(np.abs(wave)) > 1.01 or np.sqrt(np.mean(wave**2)) < 1e-5:
        raise ValueError("audio is clipped/out of range or effectively silent")
    wave = np.pad(wave, (0, frames*c.hop-len(wave))).astype(np.float32)
    spectrum = librosa.stft(wave, n_fft=c.n_fft, hop_length=c.hop, center=True, pad_mode="constant")[:, :frames]
    filters = librosa.filters.mel(sr=c.sample_rate, n_fft=c.n_fft, n_mels=c.n_mels)
    mel = np.log(np.maximum(filters @ np.abs(spectrum)**2, 1e-5)).T
    f0 = fcpe_f0(wave, frames, c)
    voiced = f0 > 0
    pitch = np.where(voiced, np.log(np.maximum(np.nan_to_num(f0, nan=200.0), 1)/200.0), 0)
    rms = librosa.feature.rms(y=wave, frame_length=c.n_fft, hop_length=c.hop, center=True, pad_mode="constant")[0, :frames]
    prosody = np.stack((pitch, voiced.astype(np.float32), np.log(np.maximum(rms, 1e-5))), axis=-1)
    return {"wave": torch.from_numpy(wave), "mel": torch.from_numpy(mel.astype(np.float32)),
            "prosody": torch.from_numpy(prosody.astype(np.float32))}
