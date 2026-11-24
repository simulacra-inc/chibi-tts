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
