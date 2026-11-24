"""Text to 24 kHz audio, stage by stage.

    model = load("runs/chibi-tts-small")
    reader = chibi_tts.text.reader("runs/chibi-yomi-base", "runs/chibi-yomi-words.tsv")
    wave, utterances = speak(model, reader, "おはようございます。", "yamato")

``speak`` cuts the text into sentences, has chibi-yomi read each as layer 1, turns layer 1 into ids and pitch values
(``model_input``) and runs ``synthesize``, which calls the stages below in order and keeps what each gave. The same
inputs and seed give the same samples.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from . import config as checkpoint
from . import text as text_processing
from .model import ChibiTTS, UtteranceTooLong
from .text import finished, model_input, read, sentences, shorter

PEAK = 0.99
# speak leaves this many tokens of max_tokens unused, as the browser did.
TOKEN_MARGIN = 12


class NothingToSay(ValueError):
    """No sentence of the text had anything to read: only marks, emoji, other scripts and the like."""


def load(folder, device="cpu"):
    """The model of a checkpoint folder, with its config.json (without the model's fields) as ``model.card``."""
    config, card, weights = checkpoint.load(folder)
    model = ChibiTTS(config)
    model.load_state_dict(weights)
    model.card = card
    return model.to(device).eval()


def encode(model, ids, stress, voices, lengths):
    return model.encode(ids, stress, lengths, voices)


def durations(model, hidden, mask, ids, speed):
    return model.predict_durations(hidden, mask, ids, speed)


def expand(model, hidden, durations, mask, voices):
    return model.expand(hidden, durations, mask, voices)


def widen_pitch(prosody, frame_mask, pitch_range):
    """Scale the pitch movement around each utterance's voiced mean."""
    if pitch_range == 1.0:
        return prosody
    voiced = ((prosody[..., 1] > 0) & frame_mask).to(prosody.dtype)
    mean = (prosody[..., 0] * voiced).sum(1, keepdim=True) / voiced.sum(1, keepdim=True).clamp_min(1)
    pitch = mean + (prosody[..., 0] - mean) * pitch_range
    return torch.cat((pitch[..., None], prosody[..., 1:]), dim=-1) * frame_mask[..., None]


def prosody(model, frames, frame_mask, ids, durations, pitch_range):
    """``(hidden, prosody)``: log pitch, voicing logit and energy per frame. Vowels are voiced, even where the voicing
    predictor learned the pitch tracker's misses."""
    hidden, predicted = model.predict_prosody(frames, frame_mask)
    ends = durations.cumsum(1)
    frame = torch.arange(frames.shape[1], device=ids.device)[None].expand(ids.shape[0], -1).contiguous()
    owner = torch.searchsorted(ends, frame, right=True).clamp(max=ids.shape[1] - 1)
    vowel = model.vowel_tokens[ids].gather(1, owner) & frame_mask
    predicted = torch.cat((predicted[..., :1], torch.where(vowel, predicted[..., 1].clamp_min(2.0), predicted[..., 1])[..., None],
                           predicted[..., 2:]), dim=-1)
    return hidden, widen_pitch(predicted, frame_mask, pitch_range)


def acoustic(model, prosody_hidden, prosody, frame_mask):
    return model.decode(prosody_hidden, model.hard_prosody(prosody), frame_mask)


def noise(frame_lengths, hop, seed):
    """White noise for the noise branch. Each row is drawn at its own length, so batching never changes its audio."""
    return nn.utils.rnn.pad_sequence([torch.randn(int(n) * hop, generator=torch.Generator().manual_seed(seed + row))
                                      for row, n in enumerate(frame_lengths)], batch_first=True)


def phase_noise_white(frame_lengths, frames, config, seed):
    """White noise for ``phase_field``, each row drawn at its own length so batching never changes it."""
    c = config
    steps, smooth, bins = c.hop // c.synth_hop, c.phase_noise_smooth, c.synth_fft // 2 + 1
    rows = [torch.randn(steps * int(n) + 3 + 2 * smooth, bins, generator=torch.Generator().manual_seed(seed + 104729 + row))
            for row, n in enumerate(frame_lengths)]
    white = nn.utils.rnn.pad_sequence(rows, batch_first=True)
    return F.pad(white, (0, 0, 0, steps * frames + 3 + 2 * smooth - white.shape[1]))


def phase_field(white, depth, config):
    """Phase noise for the harmonic filter in radians [B, steps, bins] from white noise [B, steps + 2 * smooth, bins]:
    smoothed over time with a unit-norm Hann kernel, scaled by each row's ``depth`` [B] and ramped in from
    ``phase_noise_start`` to ``phase_noise_full`` Hz."""
    c = config
    width = 2 * c.phase_noise_smooth + 1
    kernel = torch.hann_window(width + 2, dtype=torch.float64)[1:-1]
    kernel = (kernel / kernel.norm()).tolist()
    steps = white.shape[1] - (width - 1)
    # Shifted copies summed in this order: the published samples were made so.
    smoothed = sum(weight * white[:, j:j + steps] for j, weight in enumerate(kernel))
    hz = torch.arange(white.shape[-1], device=white.device, dtype=white.dtype) * (c.sample_rate / c.synth_fft)
    ramp = ((hz - c.phase_noise_start) / (c.phase_noise_full - c.phase_noise_start)).clamp(0, 1)
    return smoothed * depth.to(white.dtype)[:, None, None] * ramp


def harmonic_phase(config, voices, frame_lengths, frames, seed, phase_noise):
    """The phase noise of the voices' rows, or None when none of them has any."""
    depth = torch.tensor(phase_noise, device=voices.device)[voices]
    if not bool((depth > 0).any()):
        return None
    white = phase_noise_white(frame_lengths, frames, config, seed).to(voices.device)
    return phase_field(white, depth, config)


def vocode(model, acoustic, prosody, frame_lengths, pitch_shift, noise, phase):
    return model.vocoder(acoustic, model.frequency(prosody[..., 0] + pitch_shift), frame_lengths, noise=noise.to(acoustic.device),
                         harmonic_phase=phase)


def edge_gain(lead, trail, total, samples, hop):
    """Per-sample gain [B, samples] that silences the edge tokens: 0 in the first quarter of the leading silence and a
    raised-cosine rise in its second, the mirror image at the end. ``lead`` and ``trail`` are the frames of the edge
    tokens [B] and ``total`` the frames of each utterance [B]."""
    position = torch.arange(samples, device=lead.device, dtype=torch.float32)[None]
    quarter_lead = (lead.float() * hop / 4)[:, None]
    quarter_trail = (trail.float() * hop / 4)[:, None]
    end = (total.float() * hop)[:, None]
    up = torch.where(quarter_lead > 0, (position - quarter_lead) / quarter_lead.clamp_min(1.0), torch.ones_like(position))
    down = torch.where(quarter_trail > 0, (end - quarter_trail - position) / quarter_trail.clamp_min(1.0), end - position)
    return (0.5 - 0.5 * torch.cos(math.pi * up.clamp(0, 1))) * (0.5 - 0.5 * torch.cos(math.pi * down.clamp(0, 1)))


def fade_edges(model, wave, ids, lengths, durations, frame_lengths):
    last = (lengths - 1).clamp_min(0)[:, None]
    lead = torch.where(model.edge_tokens[ids[:, 0]], durations[:, 0], torch.zeros_like(durations[:, 0]))
    trail = torch.where(model.edge_tokens[ids.gather(1, last)[:, 0]], durations.gather(1, last)[:, 0], torch.zeros_like(lead))
    return wave * edge_gain(lead, trail, frame_lengths, wave.shape[1], model.config.hop).to(wave.dtype)


@torch.inference_mode()
def synthesize(model, ids, stress, voices, lengths, speed=1.0, pitch_shift=0.0, seed=0, pitch_range=1.0, fixed_durations=None,
               phase_noise=None):
    """Every stage for a batch: ids, stress [B, N], voices and lengths [B]. Returns a dict of each stage's output, with
    ``wave`` [B, samples] and ``samples`` [B]. ``fixed_durations`` [B, N] sets the timing instead of ``speed``;
    ``phase_noise`` (radians per voice of the model) replaces the model's own."""
    if not math.isfinite(speed) or not 0.25 <= speed <= 4 or not math.isfinite(pitch_shift) or not 0 <= pitch_range <= 3:
        raise ValueError("speed must be between 0.25 and 4, pitch_shift finite and pitch_range between 0 and 3")
    c = model.config
    out = {}
    out["hidden"], mask = encode(model, ids, stress, voices, lengths)
    if fixed_durations is None:
        out["durations"] = durations(model, out["hidden"], mask, ids, speed)
    elif fixed_durations.shape != ids.shape:
        raise ValueError("durations must give frames for every token")
    else:
        out["durations"] = fixed_durations.to(ids.device) * mask
    out["frames"], frame_mask, out["frame_lengths"] = expand(model, out["hidden"], out["durations"], mask, voices)
    out["prosody_hidden"], out["prosody"] = prosody(model, out["frames"], frame_mask, ids, out["durations"], pitch_range)
    out["acoustic"] = acoustic(model, out["prosody_hidden"], out["prosody"], frame_mask)
    out["noise"] = noise(out["frame_lengths"], c.hop, seed)
    out["phase"] = harmonic_phase(c, voices, out["frame_lengths"], out["acoustic"].shape[1], seed,
                                  c.phase_noise if phase_noise is None else tuple(phase_noise))
    out["source_filter"] = vocode(model, out["acoustic"], out["prosody"], out["frame_lengths"], pitch_shift, out["noise"], out["phase"])
    out["wave"] = fade_edges(model, out["source_filter"], ids, lengths, out["durations"], out["frame_lengths"])
    out["samples"] = out["frame_lengths"] * c.hop
    out["frame_mask"] = frame_mask
    return out


def utterance(model, ids, stress, voice, speed=1.0, pitch_shift=0.0, seed=0, pitch_range=1.0):
    """One utterance's samples [samples] and the stages' outputs, from its ids and pitch values."""
    device = next(model.parameters()).device
    out = synthesize(model, torch.tensor([ids], device=device), torch.tensor([stress], device=device),
                     torch.tensor([model.config.voices.index(voice)], device=device), torch.tensor([len(ids)], device=device),
                     speed, pitch_shift, seed, pitch_range)
    wave = out["wave"][0, :int(out["samples"][0])].cpu()
    if not torch.isfinite(wave).all():
        raise RuntimeError("the model made non-finite audio")
    return wave, out


def limit_peak(wave, peak=PEAK):
    """``wave`` scaled down as a whole when its loudest sample is above ``peak``."""
    loudest = float(wave.abs().max()) if wave.numel() else 0.0
    return wave * (peak / loudest) if loudest > peak else wave


def speak(model, reader, text, voice, speed=1.0, pitch_shift=0.0, seed=0, pitch_range=1.0, peak=PEAK):
    """Text of any length: ``(wave, utterances)``, each utterance ``(text, symbols, ids, stress)``.

    A text without a final mark gets 。. Sentences are read one at a time and joined, the n-th with seed ``seed + n``. A
    sentence too long for the model is cut after commas, then in halves; one with nothing to read is skipped, and
    ``NothingToSay`` is raised when no sentence could be read. The audio is scaled down to ``peak`` when louder
    (``None`` keeps it)."""
    if voice not in model.config.voices:
        raise ValueError(f"the model has no voice {voice!r}; it has {', '.join(model.config.voices)}")
    limit = model.config.max_tokens - TOKEN_MARGIN
    waves, spoken = [], []

    def say(piece):
        layer = read(reader, piece)
        if layer is None:
            return
        symbols, ids, stress = model_input(*layer)
        if len(ids) <= limit:
            try:
                wave, _ = utterance(model, ids, stress, voice, speed, pitch_shift, seed + len(waves), pitch_range)
            except UtteranceTooLong:
                pass
            else:
                waves.append(wave)
                spoken.append((piece, symbols, ids, stress))
                return
        pieces = shorter(piece)
        if not pieces:
            raise ValueError(f"one word is too long to speak: {piece[:40]!r}")
        for part in pieces:
            say(part)

    for sentence in sentences(finished(text)):
        say(sentence)
    if not waves:
        raise NothingToSay("no sentence of the text had anything to read")
    wave = torch.cat(waves)
    return (wave if peak is None else limit_peak(wave, peak)), spoken


def main(argv=None):
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(prog="chibi-tts speak", description="Read Japanese text aloud into a WAVE file.")
    parser.add_argument("--model", type=Path, required=True, help="the checkpoint folder")
    parser.add_argument("--yomi", type=Path, required=True, help="the chibi-yomi checkpoint folder")
    parser.add_argument("--yomi-words", type=Path, required=True, help="chibi-yomi's English word dictionary")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--text-file", type=Path, help="UTF-8 text")
    parser.add_argument("--voice", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--pitch-shift", type=float, default=0.0, help="added to log F0 (0.058 is about a semitone)")
    parser.add_argument("--pitch-range", type=float, default=1.0, help="scales pitch movement around the mean")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    import soundfile as sf
    model = load(args.model, args.device)
    if args.voice not in model.config.voices:
        parser.error(f"--voice: the model has the voices {', '.join(model.config.voices)}")
    text = args.text if args.text is not None else args.text_file.read_text(encoding="utf-8")
    try:
        reader = text_processing.reader(args.yomi, args.yomi_words, args.device)
        wave, spoken = speak(model, reader, text, args.voice, args.speed, args.pitch_shift, args.seed, args.pitch_range)
    except NothingToSay:
        parser.exit(1, "読める文がなかったので、ファイルは書き出していません。chibi-tts は日本語の文だけを読みます。\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.output, wave.numpy(), model.config.sample_rate, subtype="FLOAT")
    for _, symbols, _, _ in spoken:
        print(" ".join(symbols))
    print(f"wrote {len(wave) / model.config.sample_rate:.2f} s in {len(spoken)} utterances to {args.output}")
