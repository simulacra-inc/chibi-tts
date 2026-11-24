"""The model's audio processing."""
import unittest
import numpy as np
from chibi_tts.config import Config


class TrimTests(unittest.TestCase):
    def test_silence_before_and_after_the_speech_is_cut_to_the_margins(self):
        from chibi_tts.audio import trim_edges
        c = Config(voices=("yamato", "mio"))
        rng = np.random.default_rng(0)
        rate = c.sample_rate

        def tone(seconds):
            return 0.3 * np.sin(2 * np.pi * 220 * np.arange(int(seconds * rate)) / rate)

        def quiet(seconds):
            return 1e-4 * rng.standard_normal(int(seconds * rate))       # 70 dB below the tone

        # Irodori-like: 0.9 s before, a pause inside the speech, 1.4 s after.
        speech = np.concatenate([tone(0.6), quiet(0.4), tone(0.5)])
        wave = np.concatenate([quiet(0.9), speech, quiet(1.4)]).astype(np.float32)
        trimmed = trim_edges(wave, c)
        self.assertAlmostEqual(len(trimmed) / rate, c.edge_lead + len(speech) / rate + c.edge_trail, delta=2 * c.hop / rate)
        # The result is one piece of the input that holds all of the speech, inner pause included.
        offset = next(int(o) for o in np.nonzero(wave == trimmed[0])[0] if np.array_equal(wave[o:o + len(trimmed)], trimmed))
        begin = int(0.9 * rate)
        self.assertLessEqual(offset, begin)
        self.assertGreaterEqual(offset + len(trimmed), begin + len(speech))
        self.assertAlmostEqual((begin - offset) / rate, c.edge_lead, delta=c.hop / rate)
        # Margins shorter than the configured ones are kept as they are.
        short = np.concatenate([quiet(0.05), speech, quiet(0.1)]).astype(np.float32)
        self.assertEqual(len(trim_edges(short, c)), len(short))
