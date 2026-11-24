"""Adding a voice: the sentences and clips it uses, its identity, and the measure that sets its phase noise."""
from collections import Counter
import unittest
import numpy as np
from chibi_tts.prepare.dataset import read_jsonl
from chibi_tts.voice import CORPUS, choose_replay, choose_texts, voice_identity
import math
from chibi_tts.voice import BANDS, choose, period_sameness


class SentenceTests(unittest.TestCase):
    def test_a_new_voice_reads_corpus_sentences_in_their_own_splits(self):
        corpus = read_jsonl(CORPUS)
        splits = {row["text_id"]: row["split"] for row in corpus}
        small = choose_texts(corpus, "w0005", 50, 10)
        large = choose_texts(corpus, "w0005", 200, 20)
        self.assertEqual(Counter(row["split"] for row in small), {"train": 50, "validation": 10, "test": 10})
        self.assertTrue(all(splits[row["text_id"]] == row["split"] and row["voices"] == ["w0005"] for row in large))
        # More sentences take the same ones and more, so a larger dataset can be cut back to a smaller one.
        self.assertLessEqual({row["text_id"] for row in small}, {row["text_id"] for row in large})
        self.assertNotEqual({row["text_id"] for row in small}, {row["text_id"] for row in choose_texts(corpus, "w0006", 50, 10)})
        with self.assertRaisesRegex(ValueError, "only"):
            choose_texts(corpus, "w0005", 50, 100_000)

    def test_the_base_clips_are_taken_in_turn_from_each_voice(self):
        rows = [{"id": f"{voice}-{split}-{n}", "voice_id": voice, "split": split}
                for voice, count in (("a", 30), ("b", 5)) for split in ("train", "test") for n in range(count)]
        # Turns go a, b, a, b, ... until a voice runs out of clips; then the others go on.
        for wanted, counts in ((1, {"a": 1}), (4, {"a": 2, "b": 2}), (9, {"a": 5, "b": 4}), (20, {"a": 15, "b": 5})):
            chosen = choose_replay(rows, {"train": wanted})
            self.assertTrue(all(row["split"] == "train" for row in chosen))
            self.assertEqual(Counter(row["voice_id"] for row in chosen), counts)
        self.assertEqual(Counter(r["voice_id"] for r in choose_replay(rows, {"train": 6, "test": 4})), {"a": 5, "b": 5})

    def test_a_new_voice_keeps_the_base_license_and_credits_its_recording(self):
        card = {"name": "chibi-tts-small", "version": "1", "license": "Apache-2.0", "source": {}, "step": 3,
                "data": [{"name": "corpus"}]}
        identity = voice_identity(card, "me")
        self.assertEqual((identity["name"], identity["license"]), ("chibi-tts-small+me", "Apache-2.0"))
        self.assertEqual(identity["data"][0], {"name": "corpus"})
        self.assertIn("me", identity["data"][-1]["use"])
        self.assertEqual(set(identity), {"name", "version", "license", "data"})


RATE, HOP = 24000, 256


def harmonics(seconds, f0, wander=0.0, seed=0):
    """A voice-like tone: 40 harmonics of ``f0``. ``wander`` (radians) moves the phase of the harmonics
    above 1 kHz a little from one period to the next, as in a recording."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * RATE)) / RATE
    periods = int(seconds * f0) + 2
    wave = np.zeros_like(t)
    for k in range(1, 41):
        phase = np.zeros(periods)
        if k * f0 > 1000:
            phase = np.cumsum(rng.normal(0, wander, periods)) * 0.5 + rng.normal(0, wander, periods)
        wave += np.sin(2 * math.pi * k * f0 * t + phase[(t * f0).astype(int)]) / k
    frames = len(t) // HOP
    return wave, np.full(frames, math.log(f0 / 200)), np.ones(frames)


class PhaseNoiseTests(unittest.TestCase):
    def test_a_repeating_waveform_is_more_alike_than_a_wandering_one(self):
        fixed = [np.median(v) for v in period_sameness(*harmonics(1.0, 160), RATE, HOP)]
        wandering = [np.median(v) for v in period_sameness(*harmonics(1.0, 160, wander=0.6), RATE, HOP)]
        self.assertEqual(len(fixed), len(BANDS))
        self.assertGreater(min(fixed), 0.99)        # repeats exactly (160 Hz: a whole number of samples per period)
        self.assertGreater(fixed[0] - wandering[0], -0.01)           # below 1 kHz the phases do not move
        self.assertGreater(fixed[1] - wandering[1], 0.05)
        self.assertGreater(fixed[2] - wandering[2], 0.05)

    def test_unvoiced_frames_are_not_measured(self):
        wave, pitch, voiced = harmonics(0.5, 180)
        self.assertEqual(period_sameness(wave, pitch, np.zeros_like(voiced), RATE, HOP), [[] for _ in BANDS])

    def test_the_smallest_depth_that_reaches_the_teacher_is_chosen(self):
        teacher = [0.96, 0.78, 0.65, 0.38]
        student = {0.0: [0.96, 0.86, 0.73, 0.39], 0.6: [0.96, 0.83, 0.67, 0.37], 1.0: [0.95, 0.78, 0.58, 0.35],
                   1.4: [0.95, 0.72, 0.51, 0.33]}
        self.assertEqual(choose({"teacher": teacher, "student": student}), 1.0)
        # A student already as varied as its teacher (within the tolerance) gets none.
        self.assertEqual(choose({"teacher": [0.99, 0.979, 0.853, 0.67], "student": {0.0: [0.99, 0.983, 0.858, 0.66],
                                                                                    0.4: [0.99, 0.97, 0.83, 0.64]}}), 0.0)
        # When no depth reaches it, the strongest one tried.
        self.assertEqual(choose({"teacher": [0.9, 0.5, 0.4, 0.3], "student": student}), 1.4)
