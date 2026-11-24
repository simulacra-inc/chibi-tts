"""Forced alignment and its checks. No recogniser is downloaded: the tests give the alignment the emission frames, or a
stand-in recogniser with made-up scores."""
import itertools
import json
from types import SimpleNamespace
import unittest
import numpy as np
import torch
from chibi_tts.prepare import align
from chibi_tts.prepare.align import (ALIGNER_LABEL_FALLBACK, ALIGNER_MODEL, ALIGNER_RATE, ALIGNER_STRIDE, AlignmentSettings, PhoneRecognizer,
                             align_utterance, assemble, frame_energy_db, pause_carrier, silence_mask, token_spans)
from chibi_tts.config import Config
from chibi_tts.text import PHONE_SET, UNK, model_input
from conftest import layer1


SETTINGS = AlignmentSettings()


HOP, RATE = 256, 24000


def cached_recogniser_file(name):
    """A file of the recogniser from the local Hugging Face cache, or None (never downloads)."""
    try:
        from huggingface_hub import hf_hub_download
        with open(hf_hub_download(ALIGNER_MODEL, name, local_files_only=True), encoding="utf-8") as stream:
            return json.load(stream)
    except Exception:
        return None


class FakeRecognizer:
    """In place of the HuBERT recogniser: every phone is emitted on the 20 ms frame given for it, blank elsewhere."""

    blank = 0

    def __init__(self, onsets, frames):
        self.onsets, self.frames, self.asked = onsets, frames, []

    def label(self, symbol):
        self.asked.append(symbol)
        return len(self.asked)            # a label of its own for every phone, in order

    def log_probs(self, wave, sample_rate):
        scores = np.full((self.frames, len(self.onsets) + 1), np.log(0.01 / len(self.onsets)), dtype=np.float32)
        scores[:, 0] = np.log(0.99)
        for label, frame in enumerate(self.onsets, start=1):
            scores[frame] = np.log(0.01 / len(self.onsets))
            scores[frame, label] = np.log(0.99)
        return scores


def collapse(path, blank=0):
    out, previous = [], blank
    for label in path:
        if label != blank and label != previous:
            out.append(label)
        previous = label
    return out


class AlignmentTests(unittest.TestCase):
    def test_the_spans_are_those_of_the_best_path_by_exhaustive_search(self):
        rng = np.random.default_rng(3)
        for labels in ([1, 2], [1, 1, 2], [2, 1, 2]):
            log_probs = np.log(rng.dirichlet(np.ones(3), size=7)).astype(np.float32)
            best, best_path = -np.inf, None
            for path in itertools.product(range(3), repeat=7):
                if collapse(path) == labels:
                    score = sum(log_probs[t, s] for t, s in enumerate(path))
                    if score > best:
                        best, best_path = score, path
            spans, previous = [], 0
            for frame, label in enumerate(best_path):
                if label and label != previous:
                    spans.append((frame, frame))
                elif label:
                    spans[-1] = (spans[-1][0], frame)
                previous = label
            self.assertEqual(token_spans(log_probs, labels), spans)
        with self.assertRaises(ValueError):
            token_spans(np.zeros((2, 3), dtype=np.float32), [1, 1])     # a repeat needs a blank between

    def test_durations_follow_emission_onsets_and_cover_every_frame(self):
        # はあ しい、とお？ : two accent phrases, a pause after the comma, a question at the end.
        symbols = ("<bos>", "h", "a", "<sp>", "sh", "i", "_", "t", "o", "?", "<eos>")
        # Emission frames (20 ms each) of the six phones; a long gap before "t" holds a pause.
        spans = [(10, 10), (15, 16), (30, 30), (34, 34), (70, 70), (75, 75)]
        frames = 190
        silent = np.zeros(frames, dtype=bool)
        silent[:16] = True          # leading silence
        silent[90:120] = True       # pause after the comma
        silent[170:] = True         # trailing silence
        durations = assemble(symbols, spans, frames, silent, HOP, RATE, SETTINGS)
        self.assertEqual(int(durations.sum()), frames)
        self.assertEqual(len(durations), len(symbols))
        self.assertTrue(all(durations[i] >= 1 for i in (1, 2, 4, 5, 7, 8)))
        self.assertEqual(durations[0], 16)                       # BOS takes the leading silence
        self.assertEqual(durations[3], 0)                        # accent phrase boundary without a pause
        self.assertEqual(durations[6], 30)                       # the pause token carries the pause
        self.assertEqual(durations[9], 0)                        # final question mark: EOS owns trailing silence
        self.assertEqual(durations[10], 20)
        # "a" starts 19 ms before its first emission frame (15 * 20 ms) and lasts to the next onset.
        start = int(np.ceil((15 * 0.02 + SETTINGS.onset_offset_seconds) * RATE / HOP))
        self.assertEqual(int(durations[:2].sum()), start)
        self.assertEqual(int(durations[:3].sum()), int(np.ceil((30 * 0.02 + SETTINGS.onset_offset_seconds) * RATE / HOP)))
        # A pause between two accent phrases with no comma in the text goes to the phrase boundary.
        silent = np.zeros(frames, dtype=bool)
        silent[35:50] = True
        durations = assemble(symbols, spans, frames, silent, HOP, RATE, SETTINGS)
        self.assertEqual((durations[3], durations[6]), (15, 0))
        self.assertEqual(int(durations.sum()), frames)

    def test_the_pause_goes_to_the_strongest_token_between_two_phones(self):
        symbols = ("a", "<sp>", "_", "?", "<sp>", "k")
        self.assertEqual(pause_carrier(symbols, [1, 2]), 2)      # a pause outranks an accent phrase boundary
        self.assertEqual(pause_carrier(symbols, [3, 4]), 3)      # so does a question
        self.assertEqual(pause_carrier(symbols, [4]), 4)

    def test_short_silences_stay_with_phones_and_bad_input_is_rejected(self):
        symbols = ("<bos>", "k", "a", "<sp>", "t", "o", "<eos>")
        spans = [(5, 5), (12, 12), (22, 22), (30, 30)]
        silent = np.zeros(80, dtype=bool)
        silent[28:32] = True                                     # a 4-frame stop closure is not a pause
        durations = assemble(symbols, spans, 80, silent, HOP, RATE, SETTINGS)
        self.assertEqual(durations[3], 0)
        self.assertEqual(int(durations.sum()), 80)
        with self.assertRaises(ValueError):
            assemble(symbols, spans[:-1], 80, silent, HOP, RATE, SETTINGS)
        with self.assertRaises(ValueError):                      # more phones than frames can hold
            assemble(symbols, [(0, 0), (1, 1), (2, 2), (3, 3)], 3, np.zeros(3, dtype=bool), HOP, RATE, SETTINGS)

    def test_the_silence_of_a_geminate_stays_with_its_phones(self):
        # がっこう: the closure of っ (cl) is silent and can be long, but it is a phone, not a pause.
        symbols = ("<bos>", "g", "a", "cl", "k", "o", "o", "<eos>")
        spans = [(5, 5), (8, 8), (14, 14), (24, 24), (28, 28), (32, 32)]
        silent = np.zeros(100, dtype=bool)
        silent[27:44] = True                                     # 17 frames of closure: longer than a pause
        durations = assemble(symbols, spans, 100, silent, HOP, RATE, SETTINGS)
        self.assertEqual(int(durations.sum()), 100)
        self.assertTrue(all(durations[i] >= 1 for i in range(1, 7)))
        owner = np.repeat(np.arange(len(symbols)), durations)
        self.assertEqual(set(owner[27:44].tolist()), {3})         # cl holds the whole closure
        self.assertEqual((durations[0], durations[7]), (0, 0))   # no edge silence here

    def test_a_recording_is_heard_between_its_pauses_without_losing_a_frame(self):
        import torch
        from types import SimpleNamespace

        class Local(torch.nn.Module):
            """Scores each 20 ms frame from its own 25 ms of audio only, as a convolution front end does."""
            dtype = torch.float32

            def forward(self, values):
                frames = values[0].unfold(0, 400, align.ALIGNER_STRIDE)
                return SimpleNamespace(logits=torch.stack((frames.mean(1), frames.abs().max(1).values, frames[:, 0]), -1)[None])
        recognizer = object.__new__(align.PhoneRecognizer)
        recognizer.torch, recognizer.device, recognizer.model = torch, torch.device("cpu"), Local()
        rng = np.random.default_rng(3)
        speech, pause = (lambda seconds: rng.normal(0, 0.1, int(16000 * seconds))), (lambda seconds: np.zeros(int(16000 * seconds)))
        wave = np.concatenate((speech(1.3), pause(0.5), speech(2.1), pause(0.15), speech(0.7), pause(0.6), speech(1.05)))
        self.assertEqual(len(align.pause_cuts(wave)), 4)              # the 0.15 s pause is too short to split at
        whole = recognizer._recognize(wave)
        heard = recognizer.log_probs(wave, 16000)
        self.assertEqual(heard.shape, whole.shape)
        np.testing.assert_allclose(heard, whole, rtol=0, atol=1e-6)   # silence before and after a stretch is what it heard
        single = speech(3.0)
        np.testing.assert_allclose(recognizer.log_probs(single, 16000), recognizer._recognize(single), rtol=0, atol=0)

    def test_alignment_with_a_stand_in_recogniser(self):
        c = Config(voices=("yamato", "mio"))
        symbols = model_input(*layer1("k:1 a:1 # s:2 a:1 _"))[0]                    # か さ、
        frames = 120
        wave = np.zeros(frames * c.hop)
        time = np.arange(frames * c.hop) / c.sample_rate
        speech = (time > 0.3) & (time < 0.95)
        wave[speech] = 0.3 * np.sin(2 * np.pi * 220 * time[speech])
        voiced = speech[::c.hop][:frames].astype(np.float32)
        recognizer = FakeRecognizer(onsets=[16, 22, 30, 38], frames=int(len(wave) / c.sample_rate * 50))
        durations, qc = align_utterance(recognizer, symbols, wave, voiced, c, SETTINGS)
        self.assertEqual(recognizer.asked, ["k", "a", "s", "a"])                       # only the phones, in order
        self.assertEqual(sum(durations), frames)
        self.assertEqual(len(durations), len(symbols))
        self.assertTrue(all(d >= 1 for s, d in zip(symbols, durations) if s in PHONE_SET))
        self.assertGreater(durations[0], 20)                     # 0.3 s of leading silence
        self.assertGreater(durations[-1] + durations[-2], 0)     # the trailing silence after さ
        self.assertGreater(qc["token_probability_mean"], 0.9)
        with self.assertRaises(ValueError):                      # the wave must be whole frames
            align_utterance(recognizer, symbols, wave[:-1], voiced, c, SETTINGS)

    def test_phones_without_a_recogniser_label_take_their_stand_in(self):
        vocabulary = {"UNK": 1, "a": 4, "i": 5, "e": 7, "o": 8, "I": 9, "U": 10, "k": 11}
        recognizer = SimpleNamespace(vocabulary=vocabulary)
        labels = {symbol: PhoneRecognizer.label(recognizer, symbol) for symbol in ("A", "E", "O", UNK, "I", "U", "k", "a")}
        self.assertEqual(labels, {"A": 4, "E": 7, "O": 8, UNK: 1, "I": 9, "U": 10, "k": 11, "a": 4})

    def test_the_recogniser_hears_the_audio_as_it_was_trained(self):
        seen = []

        class Model:
            dtype = torch.float32

            def __call__(self, values):
                seen.append(values.numpy()[0])
                frames = values.shape[1] // ALIGNER_STRIDE          # one frame per stride, as the CTC model gives
                logits = torch.arange(frames, dtype=torch.float32)[:, None] * torch.tensor([1.0, 0.0, 0.0, 0.0])
                return SimpleNamespace(logits=logits[None])
        recognizer = object.__new__(PhoneRecognizer)
        recognizer.torch, recognizer.device, recognizer.model = torch, torch.device("cpu"), Model()
        wave = 0.01 * np.sin(np.arange(24000) * 0.05)            # one quiet second at 24 kHz
        pad = align.ALIGNER_PAD_FRAMES * ALIGNER_STRIDE
        log_probs = recognizer.log_probs(wave, 24000)
        heard = seen[-1]
        # Resampled to 16 kHz, not normalised, with silence on both sides that the recording itself never contains.
        self.assertEqual(len(heard), ALIGNER_RATE + 2 * pad)
        self.assertEqual(float(np.abs(heard[:pad]).max()), 0.0)
        self.assertEqual(float(np.abs(heard[-pad:]).max()), 0.0)
        self.assertAlmostEqual(float(np.std(heard[pad:-pad])), 0.01 / np.sqrt(2), delta=0.002)
        # The padded frames are dropped: one frame per stride of the recording, starting at its first sample.
        self.assertEqual(len(log_probs), ALIGNER_RATE // ALIGNER_STRIDE)
        index = log_probs[:, 0] - log_probs[:, 1]                 # the fake logits carry each frame's index
        self.assertAlmostEqual(float(index[0]), align.ALIGNER_PAD_FRAMES, places=4)
        self.assertAlmostEqual(float(index[-1]), align.ALIGNER_PAD_FRAMES + len(log_probs) - 1, places=4)
        np.testing.assert_allclose(np.exp(log_probs).sum(-1), 1.0, rtol=1e-5)

    @unittest.skipUnless(cached_recogniser_file("vocab.json"), "the recogniser is not in the local Hugging Face cache")
    def test_every_inventory_phone_is_a_label_of_the_cached_recogniser(self):
        vocabulary = cached_recogniser_file("vocab.json")
        recognizer = SimpleNamespace(vocabulary=vocabulary)
        for phone in sorted(PHONE_SET | {UNK}):
            self.assertIn(PhoneRecognizer.label(recognizer, phone), vocabulary.values(), phone)
        self.assertTrue(set(ALIGNER_LABEL_FALLBACK.values()) <= set(vocabulary))
        preprocessor = cached_recogniser_file("preprocessor_config.json")
        if preprocessor:
            self.assertFalse(preprocessor["do_normalize"])
            self.assertEqual(ALIGNER_RATE, preprocessor["sampling_rate"])
        self.assertEqual(ALIGNER_STRIDE / ALIGNER_RATE, 0.02)

    def test_energy_silence_detection(self):
        wave = np.zeros(HOP * 100)
        wave[HOP * 30:HOP * 70] = 0.3 * np.sin(np.arange(HOP * 40) * 0.2)
        wave += 1e-4 * np.random.default_rng(0).standard_normal(len(wave))
        level = frame_energy_db(wave, HOP)
        silent, threshold = silence_mask(level, SETTINGS)
        self.assertEqual(len(level), 100)
        self.assertTrue(silent[:28].all() and silent[72:].all())
        self.assertFalse(silent[31:69].any())
        self.assertLess(threshold, -30)

    def test_weak_run_counts_consecutive_weak_phones(self):
        symbols = ["<bos>", "a", "k", "a", "t", "a", "n", "a", "<eos>"]
        phones = len(symbols) - 2
        durations = [2] + [3] * phones + [2]
        frames = sum(durations)
        spans = [(i, i) for i in range(phones)]
        labels = list(range(1, phones + 1))
        for weak, expected in (([], 0), ([1, 2, 3], 3), ([0, 2, 4], 1), ([4, 5], 2)):
            log_probs = np.full((phones, phones + 1), np.log(1e-3))
            for i, label in enumerate(labels):
                log_probs[i, label] = np.log(0.01 if i in weak else 0.9)
            qc = align.quality(symbols, durations, spans, log_probs, labels, np.ones(frames, dtype=bool), 256, 24000)
            self.assertEqual(qc["weak_run"], expected, weak)
