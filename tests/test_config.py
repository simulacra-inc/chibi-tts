from dataclasses import replace
import json
import unittest
from unittest.mock import patch

import pytest
import torch

from chibi_tts import config as checkpoint
from chibi_tts import text
from chibi_tts.config import Config
from chibi_tts.infer import load
from chibi_tts.model import ChibiTTS
from conftest import small_config

IDENTITY = {"name": "test", "version": "1", "license": "Apache-2.0", "source": {"repository": "here", "commit": "abc"},
            "data": [{"name": "synthetic", "source": "tests", "license": "CC0-1.0", "use": "everything"}]}


def test_a_checkpoint_folder_gives_back_the_model_and_its_identity(tmp_path):
    model = ChibiTTS(small_config(phase_noise=(1.2, 0.0)))
    checkpoint.save(tmp_path, model, IDENTITY, 1234)
    loaded = load(tmp_path)
    assert loaded.config == model.config
    assert {k: loaded.card[k] for k in IDENTITY} == IDENTITY and loaded.card["step"] == 1234
    for name, tensor in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], tensor)
    card = json.loads((tmp_path / "config.json").read_text())
    assert card["input"]["layout"] == "ja-l1-1" and card["input"]["devoice"] == "devoice-v2"
    assert card["voices"] == ["yamato", "mio"] and card["phase_noise"] == [1.2, 0.0]


@pytest.mark.parametrize("change", [
    lambda card: card.pop("hop"),                               # nothing is filled in from a default
    lambda card: card.update(new_setting=1),                    # nothing unknown is ignored
    lambda card: card.update(format=0),
    lambda card: card["input"].update(devoice="devoice-v1"),    # made for another rule
    lambda card: card.update(license=""),
    lambda card: card.update(data="everything"),
])
def test_a_checkpoint_that_is_not_complete_and_of_this_form_is_refused(tmp_path, change):
    checkpoint.save(tmp_path, ChibiTTS(small_config()), IDENTITY, 0)
    card = json.loads((tmp_path / "config.json").read_text())
    change(card)
    (tmp_path / "config.json").write_text(json.dumps(card))
    with pytest.raises(ValueError):
        load(tmp_path)


def test_features_made_for_the_published_model_stay_usable():
    # The digest the features of the published model's training data were made under (data/main/features on Modal).
    assert Config(voices=("yamato", "mio")).acoustic_fingerprint == "8be6a790e9f73841cdd23e2554afb496e8758d614bc792d1084740b52621d514"


def test_settings_that_cannot_work_are_refused():
    for changes in ({"voices": ()}, {"voices": ("a", "a")}, {"heads": 5}, {"synth_fft": 256}, {"kernel": 4},
                    {"phase_noise": (1.0,)}, {"phase_noise": (1.0, -1.0)}, {"harmonic_limit": 0.5}):
        with pytest.raises(ValueError):
            Config(**{"voices": ("a", "b"), **changes})


class FingerprintTests(unittest.TestCase):
    def test_existing_acoustic_features_stay_compatible_while_tokens_are_versioned_separately(self):
        c = Config(voices=("yamato", "mio"))
        changed = replace(c, channels=128, dropout=0.2, acoustic_layers=3, cep_causal=64)
        self.assertEqual(c.acoustic_fingerprint, changed.acoustic_fingerprint)      # model changes reuse features
        self.assertNotEqual(c.acoustic_fingerprint, replace(c, n_mels=40).acoustic_fingerprint)
        # Pitch tracked up to another ceiling is another pitch track: those files are not reused.
        self.assertNotEqual(c.acoustic_fingerprint, replace(c, f0_max=600.0).acoustic_fingerprint)
        baseline = c.acoustic_fingerprint
        with patch.object(text, "LAYOUT", "ja-l1-999"), patch.object(text, "DEVOICE", "devoice-v9"):
            self.assertEqual(c.acoustic_fingerprint, baseline)                      # a front-end change does not touch acoustics
