"""The gate on alignments and the feature rows annotation reads."""
import json
import unittest
from chibi_tts.prepare.annotate import gate
from chibi_tts.config import Config
from dataclasses import replace
from pathlib import Path
import tempfile
from chibi_tts.prepare.annotate import load_acoustic_rows


class GateTests(unittest.TestCase):
    def test_quality_gate_names_every_reason(self):
        limits = {"max_weak_phone_fraction": 0.25, "max_weak_run": 2, "min_token_probability": 0.5, "max_phone_frames": 70,
                  "min_vowel_voiced": 0.5, "min_phones_per_second": 4.0, "max_phones_per_second": 30.0}
        good = {"weak_phone_fraction": 0.02, "weak_run": 2, "token_probability_mean": 0.85, "max_phone_frames": 30,
                "vowel_voiced": 0.93, "phones_per_second": 12.5}
        self.assertEqual(gate(good, limits), [])
        bad = {"weak_phone_fraction": 0.4, "weak_run": 3, "token_probability_mean": 0.3, "max_phone_frames": 90,
               "vowel_voiced": 0.2, "phones_per_second": 40.0}
        self.assertEqual(gate(bad, limits), ["weak_alignment", "misread_word", "low_confidence", "overlong_phone",
                                             "vowels_not_voiced", "implausible_rate"])
        # One misread word: the utterance as a whole looks fine, but three weak phones follow each other.
        misread = {**good, "weak_phone_fraction": 0.07, "weak_run": 3}
        self.assertEqual(gate(misread, limits), ["misread_word"])


class AcousticRowTests(unittest.TestCase):
    def test_annotation_reads_features_of_these_settings_and_voices_only(self):
        with tempfile.TemporaryDirectory() as directory:
            first, second = Config(voices=("yamato", "mio")).voices
            legacy = Path(directory) / "train.jsonl"
            # The annotation step reads feature files made with the current audio settings only.
            (Path(directory) / "train.preparation.json").write_text(json.dumps({"complete": True}))
            rows = [{"id": "a", "acoustic": Config(voices=("yamato", "mio")).acoustic_fingerprint, "speaker": first},
                    {"id": "b", "acoustic": Config(voices=("yamato", "mio")).acoustic_fingerprint, "speaker": second}]
            legacy.write_text("".join(json.dumps(r) + "\n" for r in rows))
            self.assertEqual(len(load_acoustic_rows(Path(directory), "train", Config(voices=("yamato", "mio")))), 2)
            legacy.write_text(json.dumps({"id": "a", "acoustic": replace(Config(voices=("yamato", "mio")), f0_max=600.0).acoustic_fingerprint,
                                          "speaker": first}) + "\n")
            with self.assertRaisesRegex(ValueError, "other acoustic settings"):
                load_acoustic_rows(Path(directory), "train", Config(voices=("yamato", "mio")))
            # A voice the model does not have is refused before any work is done on it.
            legacy.write_text(json.dumps({"id": "a", "acoustic": Config(voices=("yamato", "mio")).acoustic_fingerprint, "speaker": first + "-other"}) + "\n")
            with self.assertRaisesRegex(ValueError, "unknown voice"):
                load_acoustic_rows(Path(directory), "train", Config(voices=("yamato", "mio")))
