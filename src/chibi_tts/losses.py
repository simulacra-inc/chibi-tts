"""What training minimizes, and one optimization step: the model's own terms, spectral distances, and the waveform
critics of the adversarial phase. Training only."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm

from .model import ChibiTTS

WEIGHTS = {"duration": 1.0, "pause": 1.0, "pitch": 2.0, "pitch_spread": 2.0, "voicing": 1.0, "energy": 1.0, "mel_head": 2.0,
           "stft": 2.0, "mel": 10.0}
SEMITONES = 12 / math.log(2)


def masked_mean(value, mask):
    return (value * mask).sum() / mask.sum().clamp_min(1)


def magnitude(wave, fft, hop, window):
    spectrum = torch.stft(wave.float(), fft, hop, window=window, center=True, pad_mode="constant", return_complex=True)
    # sqrt(re^2 + im^2 + eps): finite gradient at exact zeros (padding, silence).
    return torch.view_as_real(spectrum).square().sum(-1).add(1e-9).sqrt()


def mel_filterbank(sample_rate, fft, n_mels):
    """Slaney-scale triangular filters with area normalisation, [n_mels, bins]."""
    step, knee, slope = 200.0 / 3, 1000.0, math.log(6.4) / 27

    def to_hz(mel):
        return torch.where(mel < knee / step, mel * step, knee * torch.exp((mel - knee / step) * slope))
    top = knee / step + math.log(sample_rate / 2 / knee) / slope if sample_rate / 2 > knee else sample_rate / 2 / step
    points = to_hz(torch.linspace(0, top, n_mels + 2, dtype=torch.float64))
    bins = torch.linspace(0, sample_rate / 2, fft // 2 + 1, dtype=torch.float64)
    rising = (bins[None] - points[:-2, None]) / (points[1:-1] - points[:-2])[:, None]
    falling = (points[2:, None] - bins[None]) / (points[2:] - points[1:-1])[:, None]
    weights = torch.minimum(rising, falling).clamp_min(0) * (2.0 / (points[2:] - points[:-2]))[:, None]
    return weights.float()


class SpectralLoss(nn.Module):
    """Multi-resolution STFT and log-mel distances over whole utterances.

    Frames whose centre lies beyond an utterance's length are masked, so padded
    batches give the same value as the utterances would alone. No parameters.
    """

    def __init__(self, sample_rate, resolutions=((512, 128), (1024, 256), (2048, 512)), mel=(1024, 256, 80)):
        super().__init__()
        self.resolutions, self.mel = tuple(resolutions), tuple(mel)
        for fft in {fft for fft, _ in self.resolutions} | {self.mel[0]}:
            self.register_buffer(f"window_{fft}", torch.hann_window(fft), persistent=False)
        self.register_buffer("filters", mel_filterbank(sample_rate, self.mel[0], self.mel[2]), persistent=False)

    def log_mel(self, wave):
        fft, hop, _ = self.mel
        return torch.log((self.filters @ magnitude(wave, fft, hop, getattr(self, f"window_{fft}"))).clamp_min(1e-5))

    def forward(self, predicted, target, lengths):
        total = predicted.new_zeros((), dtype=torch.float32)
        for fft, hop in self.resolutions:
            window = getattr(self, f"window_{fft}")
            p, t = magnitude(predicted, fft, hop, window), magnitude(target, fft, hop, window)
            mask = (torch.arange(p.shape[-1], device=p.device)[None] * hop < lengths[:, None]).float()[:, None]
            logarithmic = ((p.clamp_min(1e-5).log() - t.clamp_min(1e-5).log()).abs() * mask).sum() / (mask.sum() * p.shape[1]).clamp_min(1)
            # Spectral convergence per utterance; the floor keeps silent input finite.
            convergence = (((p - t).square() * mask).sum((1, 2)) + 1e-9).sqrt() / (t.square() * mask).sum((1, 2)).sqrt().clamp_min(1.0)
            total = total + logarithmic + convergence.mean()
        hop = self.mel[1]
        p, t = self.log_mel(predicted), self.log_mel(target)
        mask = (torch.arange(p.shape[-1], device=p.device)[None] * hop < lengths[:, None]).float()[:, None]
        mel = ((p - t).abs() * mask).sum() / (mask.sum() * p.shape[1]).clamp_min(1)
        return total / len(self.resolutions), mel


class PeriodDiscriminator(nn.Module):
    def __init__(self, period, channels=(1, 32, 96, 192, 384)):
        super().__init__()
        self.period = period
        self.layers = nn.ModuleList(weight_norm(nn.Conv2d(a, b, (5, 1), (3, 1), (2, 0))) for a, b in zip(channels[:-1], channels[1:]))
        self.output = weight_norm(nn.Conv2d(channels[-1], 1, (3, 1), padding=(1, 0)))

    def forward(self, wave):
        wave = F.pad(wave, (0, (-wave.shape[-1]) % self.period))
        x = wave.reshape(wave.shape[0], 1, -1, self.period)
        features = []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), 0.1)
            features.append(x)
        return self.output(x), features


class SpectrogramDiscriminator(nn.Module):
    def __init__(self, fft, hop, channels=32):
        super().__init__()
        self.fft, self.hop = fft, hop
        self.register_buffer("window", torch.hann_window(fft), persistent=False)
        self.layers = nn.ModuleList([
            weight_norm(nn.Conv2d(1, channels, (3, 9), padding=(1, 4))),
            weight_norm(nn.Conv2d(channels, channels, (3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(channels, channels, (3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(channels, channels, (3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(channels, channels, (3, 3), padding=(1, 1))),
        ])
        self.output = weight_norm(nn.Conv2d(channels, 1, (3, 3), padding=(1, 1)))

    def forward(self, wave):
        x = magnitude(wave, self.fft, self.hop, self.window).transpose(1, 2)[:, None]   # [B,1,frames,bins]
        features = []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), 0.1)
            features.append(x)
        return self.output(x), features


class Discriminators(nn.Module):
    """Training-only waveform critics. Never included in an inference export."""

    def __init__(self, periods=(2, 3, 5, 7, 11), resolutions=((512, 128), (1024, 256), (2048, 512))):
        super().__init__()
        self.networks = nn.ModuleList([PeriodDiscriminator(p) for p in periods]
                                      + [SpectrogramDiscriminator(fft, hop) for fft, hop in resolutions])

    def forward(self, wave):
        return [network(wave) for network in self.networks]


def discriminator_loss(real, fake):
    return sum((r-1).square().mean() + f.square().mean()
               for (r, _), (f, _) in zip(real, fake)) / len(real)


def generator_gan_loss(real, fake):
    adversarial = sum((f-1).square().mean() for f, _ in fake) / len(fake)
    matching = sum(F.l1_loss(f, r.detach())
                   for (_, rs), (_, fs) in zip(real, fake) for r, f in zip(rs, fs))
    matching = matching / sum(len(fs) for _, fs in fake)
    return adversarial, matching


def masked_std(value, mask):
    """Standard deviation per row over the masked positions, [B]."""
    count = mask.sum(1).clamp_min(1)
    mean = (value * mask).sum(1) / count
    return (((value - mean[:, None]).square() * mask).sum(1) / count + 1e-8).sqrt()


class TrainingSystem(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.model = ChibiTTS(config)
        self.mel_head = nn.Linear(config.channels, config.n_mels)
        self.spectral = SpectralLoss(config.sample_rate)

    def objective(self, batch, teacher_probability, weights=WEIGHTS, random_phase=True):
        """``(loss, terms, auxiliary)`` on whole utterances. With ``teacher_probability`` an utterance's
        decoder is conditioned on the recorded prosody instead of the model's own predictions. The pulse
        train always follows the recorded pitch, as the target waveform does."""
        m, c = self.model, self.model.config
        hidden, token_mask = m.encode(batch["tokens"], batch["stress"], batch["token_lengths"], batch["voices"])
        output = m.duration(hidden, token_mask).float()
        # Lengths are learned where a token has frames; whether a pause has any is a separate target.
        present = batch["durations"] > 0
        duration = masked_mean((output[..., 0] - torch.log1p(batch["durations"].float())).square(), token_mask & present)
        pausable = token_mask & ~m.phone_tokens[batch["tokens"]]
        pause = masked_mean(F.binary_cross_entropy_with_logits(output[..., 1], present.float(), reduction="none"), pausable)
        frames, frame_mask, lengths = m.expand(hidden, batch["durations"], token_mask, batch["voices"])
        if not torch.equal(lengths, batch["frame_lengths"]):
            raise ValueError("durations do not sum to the acoustic frame count")
        prosody_hidden, prediction = m.predict_prosody(frames, frame_mask)
        prediction, target = prediction.float(), batch["prosody"]
        trusted = batch["pitch_trusted"]
        # Interpolated pitch only keeps the curve continuous, so it counts a tenth.
        pitch = masked_mean((prediction[..., 0] - target[..., 0]).abs(), frame_mask * (trusted + 0.1 * (1 - trusted)))
        # Matching each utterance's pitch spread keeps the contour from coming out flat.
        sung = frame_mask * target[..., 1] * trusted
        enough = (sung.sum(1) >= 10).float()
        predicted_spread, recorded_spread = masked_std(prediction[..., 0], sung), masked_std(target[..., 0], sung)
        pitch_spread = masked_mean((predicted_spread - recorded_spread).abs(), enough)
        voicing = masked_mean(F.binary_cross_entropy_with_logits(prediction[..., 1], target[..., 1], reduction="none"), frame_mask)
        energy = masked_mean((prediction[..., 2] - target[..., 2]).abs(), frame_mask)
        teacher = torch.rand(len(lengths), device=lengths.device) < teacher_probability
        condition = torch.where(teacher[:, None, None], target, m.hard_prosody(prediction.detach()))
        acoustic = m.decode(prosody_hidden, condition.to(prosody_hidden.dtype), frame_mask)
        mel_target = (batch["mel"] - c.mel_mean) / c.mel_scale
        mel_head = masked_mean((self.mel_head(acoustic).float() - mel_target).abs().mean(-1), frame_mask)
        phase = 2 * math.pi * torch.rand(len(lengths), device=lengths.device) if random_phase else None
        wave = m.vocoder(acoustic, m.frequency(target[..., 0]), lengths, phase=phase)
        stft, mel = self.spectral(wave, batch["wave"], lengths * c.hop)
        terms = dict(duration=duration, pause=pause, pitch=pitch, pitch_spread=pitch_spread, voicing=voicing, energy=energy,
                     mel_head=mel_head, stft=stft, mel=mel)
        loss = sum(weights[name] * value for name, value in terms.items())
        with torch.no_grad():
            voiced = sung
            predicted = m.predict_durations(hidden, token_mask, batch["tokens"])
            predicted_frames = predicted.sum(1)
            pause_frames = (batch["durations"] * pausable).sum().clamp_min(1)
            terms.update(
                base_loss=loss.detach(), teacher_fraction=teacher.float().mean(),
                pitch_error_semitones=SEMITONES * masked_mean((prediction[..., 0] - target[..., 0]).abs(), voiced),
                pitch_spread_ratio=masked_mean(predicted_spread / recorded_spread.clamp_min(1e-3), enough),
                voicing_accuracy=masked_mean(((prediction[..., 1] > 0) == target[..., 1].bool()).float(), frame_mask),
                pause_accuracy=masked_mean(((output[..., 1] > 0) == present).float(), pausable),
                pause_length_ratio=(predicted * pausable).sum() / pause_frames,
                duration_length_ratio=(predicted_frames / lengths).mean(),
                duration_length_error=((predicted_frames - lengths).abs() / lengths).mean())
        return loss, terms, {"wave": wave, "reconstruction": weights["stft"] * stft + weights["mel"] * mel}


def crops(fake, real, lengths, size, count):
    """Aligned random windows [B*count, size] of generated and recorded audio, and their indices."""
    size = min(size, int(lengths.min()))
    start = (torch.rand(len(lengths), count, device=fake.device) * (lengths[:, None] - size + 1)).long()
    index = (start[..., None] + torch.arange(size, device=fake.device)).flatten(1)
    return fake.gather(1, index).view(-1, size), real.gather(1, index).view(-1, size), index


def learning_rate(step, base, warmup, half_life, start=0):
    """Linear warm-up from ``start`` (the step a run was branched at), then halving every ``half_life``."""
    return base * min(1.0, (step - start + 1) / max(warmup, 1)) * 0.5 ** (step / half_life)


def teacher_probability(step, hold, ramp, final):
    """1 while the prosody predictor is still poor, then down to ``final``."""
    return 1.0 if step < hold else max(final, 1.0 - (1.0 - final) * (step - hold) / max(ramp, 1))


def set_learning_rates(optimizer, critic_optimizer, step, recipe):
    start = (recipe.get("branched_from") or {}).get("step", 0)
    for group in optimizer.param_groups:
        group["lr"] = learning_rate(step, recipe["learning_rate"], recipe["warmup"], recipe["lr_half_life"], start)
    for group in critic_optimizer.param_groups:
        group["lr"] = learning_rate(step, recipe["learning_rate"], 1, recipe["lr_half_life"], start)


def gan_scale(reconstruction, gan, wave, index, step, recipe):
    """Scale the GAN term so that its gradient at the waveform, inside the windows the critics saw, is gan_ratio times
    the reconstruction gradient. Fixed weights left it under 1%."""
    reconstruction_gradient = torch.autograd.grad(reconstruction, wave, retain_graph=True)[0].gather(1, index)
    gan_gradient = torch.autograd.grad(gan, wave, retain_graph=True)[0].gather(1, index)
    ramp = min(1.0, (step - recipe["gan_start"] + 1) / max(recipe["gan_ramp"], 1))
    scale = (recipe["gan_ratio"] * ramp * reconstruction_gradient.norm() / gan_gradient.norm().clamp_min(1e-12))
    return scale.clamp(max=recipe["gan_scale_max"]).detach()


def optimize_step(system, critics, optimizer, critic_optimizer, batch, step, recipe):
    weights = recipe["weights"]
    set_learning_rates(optimizer, critic_optimizer, step, recipe)
    optimizer.zero_grad(set_to_none=True)
    probability = teacher_probability(step, recipe["teacher_hold"], recipe["teacher_ramp"], recipe["teacher_final"])
    loss, metrics, auxiliary = system.objective(batch, probability, weights)
    if step >= recipe["gan_start"]:
        wave = auxiliary["wave"]
        fake, real, index = crops(wave, batch["wave"], batch["frame_lengths"] * system.model.config.hop, recipe["crop_samples"], recipe["crops"])
        critic_optimizer.zero_grad(set_to_none=True)
        d_loss = discriminator_loss(critics(real), critics(fake.detach()))
        d_loss.backward()
        nn.utils.clip_grad_norm_(critics.parameters(), 10, error_if_nonfinite=True)
        critic_optimizer.step()
        critics.requires_grad_(False)
        try:
            with torch.no_grad():
                real_features = critics(real)
            adversarial, matching = generator_gan_loss(real_features, critics(fake))
            gan = adversarial + recipe["feature_matching"] * matching
            scale = gan_scale(auxiliary["reconstruction"], gan, wave, index, step, recipe)
            loss = loss + scale * gan
            metrics.update(discriminator=d_loss, adversarial=adversarial, feature_matching=matching, gan_scale=scale)
            loss.backward()
        finally:
            critics.requires_grad_(True)
    else:
        loss.backward()
    grad = nn.utils.clip_grad_norm_(system.parameters(), recipe["grad_clip"], error_if_nonfinite=True)
    optimizer.step()
    return {**{k: float(v.detach()) for k, v in metrics.items()}, "loss": float(loss.detach()), "grad_norm": float(grad),
            "frames": int(batch["frame_lengths"].sum()), "utterances": len(batch["frame_lengths"])}


GAN_METRICS = ("discriminator", "adversarial", "feature_matching", "gan_scale")


def accumulate_step(system, critics, optimizer, critic_optimizer, parts, step, recipe):
    """``optimize_step`` on one batch given as ``parts``, each small enough for memory, whose gradients are summed
    before the update. A part's terms count by its share of the batch's frames and its critic terms by its share of
    the utterances, which gives the whole batch's gradient when the parts are alike. Two things differ from
    ``optimize_step``: the generator meets the critics before this step's update of them, since updating them first
    would need every part's graph kept at once, and each part sets the GAN term's scale from its own gradients."""
    weights = recipe["weights"]
    set_learning_rates(optimizer, critic_optimizer, step, recipe)
    optimizer.zero_grad(set_to_none=True)
    critic_optimizer.zero_grad(set_to_none=True)
    probability = teacher_probability(step, recipe["teacher_hold"], recipe["teacher_ramp"], recipe["teacher_final"])
    hop = system.model.config.hop
    frames = sum(int(part["frame_lengths"].sum()) for part in parts)
    utterances = sum(len(part["frame_lengths"]) for part in parts)
    # The windows are as long as the whole batch's would be.
    crop = min(recipe["crop_samples"], min(int(part["frame_lengths"].min()) for part in parts) * hop)
    adversarial_phase = step >= recipe["gan_start"]
    totals = {}
    for part in parts:
        share, count = int(part["frame_lengths"].sum()) / frames, len(part["frame_lengths"]) / utterances
        loss, metrics, auxiliary = system.objective(part, probability, weights)
        loss = share * loss
        if adversarial_phase:
            wave = auxiliary["wave"]
            fake, real, index = crops(wave, part["wave"], part["frame_lengths"] * hop, crop, recipe["crops"])
            d_loss = discriminator_loss(critics(real), critics(fake.detach()))
            (count * d_loss).backward()
            critics.requires_grad_(False)
            try:
                with torch.no_grad():
                    real_features = critics(real)
                adversarial, matching = generator_gan_loss(real_features, critics(fake))
                gan = count * (adversarial + recipe["feature_matching"] * matching)
                scale = gan_scale(share * auxiliary["reconstruction"], gan, wave, index, step, recipe)
                loss = loss + scale * gan
                metrics.update(discriminator=d_loss, adversarial=adversarial, feature_matching=matching, gan_scale=scale)
                loss.backward()
            finally:
                critics.requires_grad_(True)
        else:
            loss.backward()
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + (count if key in GAN_METRICS else share) * float(value.detach())
        totals["loss"] = totals.get("loss", 0.0) + float(loss.detach())
        del loss, metrics, auxiliary
    if adversarial_phase:
        nn.utils.clip_grad_norm_(critics.parameters(), 10, error_if_nonfinite=True)
        critic_optimizer.step()
    grad = nn.utils.clip_grad_norm_(system.parameters(), recipe["grad_clip"], error_if_nonfinite=True)
    optimizer.step()
    return {**totals, "grad_norm": float(grad), "frames": frames, "utterances": utterances}
