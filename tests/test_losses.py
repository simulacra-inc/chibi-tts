"""The spectral distances of training."""
import math
import unittest
import torch
from chibi_tts.losses import SpectralLoss, mel_filterbank


class SpectralTests(unittest.TestCase):
    def test_spectral_loss_masks_padding_and_survives_silence(self):
        loss = SpectralLoss(24000)
        torch.manual_seed(1)
        target = 0.1 * torch.randn(2, 12000)
        predicted = (target + 0.05 * torch.randn(2, 12000)).requires_grad_()
        lengths = torch.tensor([12000, 7936])
        stft, mel = loss(predicted, target, lengths)
        (stft + mel).backward()
        self.assertTrue(torch.isfinite(predicted.grad).all())
        self.assertEqual(float(predicted.grad[1, 9500:].abs().max()), 0.0)          # beyond the short utterance (plus one window)
        alone = loss(predicted[1:, :7936].detach(), target[1:, :7936], lengths[1:])
        padded = loss(torch.cat((predicted[1:, :7936].detach(), torch.zeros(1, 4064)), 1),
                      torch.cat((target[1:, :7936], torch.zeros(1, 4064)), 1), lengths[1:])
        torch.testing.assert_close(torch.stack(alone), torch.stack(padded), atol=1e-5, rtol=1e-5)
        same = loss(target, target, lengths)
        self.assertLess(float(same[0]), 1e-3)
        self.assertLess(float(same[1]), 1e-4)
        for amplitude in (0.0, 1e-7):
            output = (amplitude * torch.randn(1, 4096)).requires_grad_()
            stft, mel = loss(output, torch.zeros(1, 4096), torch.tensor([4096]))
            (stft + mel).backward()
            self.assertTrue(torch.isfinite(output.grad).all())
            self.assertTrue(math.isfinite(float(stft)) and float(stft) < 100)
        filters = mel_filterbank(24000, 1024, 80)
        self.assertEqual(filters.shape, (80, 513))
        self.assertTrue(bool((filters >= 0).all()) and bool((filters.sum(1) > 0).all()))


class AccumulationTests(unittest.TestCase):
    def test_a_batch_given_in_alike_parts_gives_the_whole_batchs_gradient(self):
        from unittest.mock import patch
        from chibi_tts.data import collate
        from chibi_tts.losses import Discriminators, TrainingSystem, accumulate_step, optimize_step
        from chibi_tts.train import RECIPE
        from conftest import sample, small_config
        c = small_config(dropout=0.0)
        items = [sample(c, voice=i % 2) for i in range(4)]
        recipe = {**RECIPE, "gan_start": 10 ** 9, "grad_clip": 1e9}

        def fixed(*size, device=None, **_):
            # Without dropout and with the same draws for every utterance, the parts meet what the whole batch meets.
            return torch.full(size, 0.25, device=device)
        gradients = []
        for parts in ([items], [items[:2], items[2:]]):
            torch.manual_seed(0)
            system, critics = TrainingSystem(c), Discriminators()
            optimizers = torch.optim.AdamW(system.parameters()), torch.optim.AdamW(critics.parameters())
            with patch("torch.rand", fixed), patch("torch.randn", fixed):
                if len(parts) == 1:
                    optimize_step(system, critics, *optimizers, collate(parts[0]), 0, recipe)
                else:
                    accumulate_step(system, critics, *optimizers, [collate(part) for part in parts], 0, recipe)
            gradients.append({name: p.grad for name, p in system.named_parameters() if p.grad is not None})
        self.assertEqual(gradients[0].keys(), gradients[1].keys())
        for name, gradient in gradients[0].items():
            torch.testing.assert_close(gradients[1][name], gradient, rtol=1e-4, atol=1e-7, msg=name)
