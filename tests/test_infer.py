import math
import unittest

import pytest
import torch

from chibi_tts import infer
from chibi_tts.infer import NothingToSay, limit_peak, phase_field, speak, synthesize, utterance
from chibi_tts.model import ChibiTTS
from chibi_tts.text import SYMBOL_TO_ID
from conftest import SYMBOLS, STRESS, Reader, small_config


def model(**changes):
    torch.manual_seed(23)
    network = ChibiTTS(small_config(**changes)).eval()
    with torch.no_grad():        # make the heads non-trivial so that the tests have teeth
        for head in (network.vocoder.harmonic, network.vocoder.noise):
            head.weight.normal_(std=0.05)
        network.duration.out.weight.zero_()
        network.duration.out.bias.fill_(math.log1p(3))
    return network


IDS = [SYMBOL_TO_ID[s] for s in SYMBOLS]


def test_the_same_seed_gives_the_same_samples_and_another_seed_others():
    network = model()
    a, _ = utterance(network, IDS, STRESS, "mio", seed=5)
    b, _ = utterance(network, IDS, STRESS, "mio", seed=5)
    c, _ = utterance(network, IDS, STRESS, "mio", seed=6)
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert a.numel() == 3 * len(IDS) * network.config.hop
    assert float(a.abs().max()) > 0.01


def test_a_row_of_a_batch_sounds_as_it_does_alone():
    network = model(phase_noise=(1.0, 0.5))
    ids = torch.tensor([IDS, IDS])
    stress = torch.tensor([STRESS, STRESS])
    ids[0, 7:], stress[0, 7:] = 0, 0                         # the first row uses only 7 tokens: real padding
    out = synthesize(network, ids, stress, torch.tensor([0, 1]), torch.tensor([7, len(IDS)]), seed=2)
    alone = synthesize(network, ids[:1, :7], stress[:1, :7], torch.tensor([0]), torch.tensor([7]), seed=2)
    n = int(alone["samples"][0])
    assert int(out["samples"][0]) == n < int(out["samples"][1])
    # Float32 rounding through exp() and two STFT round trips reaches ~1e-4; the padding bugs this guards against
    # (pitch glide into padding, shared noise stream, missing end frames) each moved samples by more than 1e-2.
    torch.testing.assert_close(out["wave"][0, :n], alone["wave"][0, :n], atol=5e-4, rtol=1e-3)
    assert float(out["wave"][0, n:].abs().max()) == 0.0


def test_phase_noise_changes_only_the_voice_that_has_it_and_only_above_its_start():
    network = model(phase_noise=(1.5, 0.0))
    for voice, changed in (("yamato", True), ("mio", False)):
        noisy, out = utterance(network, IDS, STRESS, voice)
        plain, _ = infer.utterance(model(), IDS, STRESS, voice)
        assert (out["phase"] is not None) == changed
        assert torch.equal(noisy, plain) != changed
    c = network.config
    white = torch.randn(1, 30, c.synth_fft // 2 + 1)
    field = phase_field(white, torch.tensor([1.5]), c)
    below = int(c.phase_noise_start / (c.sample_rate / c.synth_fft))
    assert float(field[..., :below + 1].abs().max()) == 0.0 and float(field.abs().max()) > 0.5


def test_the_utterance_starts_and_ends_in_silence():
    wave, out = utterance(model(), IDS, STRESS, "yamato")
    lead = int(out["durations"][0, 0]) * 256 // 4
    assert float(wave[:lead].abs().max()) == 0.0 and float(wave[-lead:].abs().max()) == 0.0


def test_sentences_are_read_one_by_one_with_their_own_seed_and_joined():
    network, reader = model(), Reader()
    wave, spoken = speak(network, reader, "あい。😀。うえお", "mio", seed=4, peak=None)
    assert [piece for piece, *_ in spoken] == ["あい。😀。", "うえお。"]     # 。 added at the end
    first, _ = utterance(network, spoken[0][2], spoken[0][3], "mio", seed=4)
    second, _ = utterance(network, spoken[1][2], spoken[1][3], "mio", seed=5)
    assert torch.equal(wave, torch.cat((first, second)))


def test_a_sentence_too_long_for_one_utterance_is_cut_at_commas_then_in_halves():
    network, reader = model(max_tokens=40), Reader()
    _, spoken = speak(network, reader, "あいうえおかきくけこ、さしすせそたちつてとなにぬねの。", "mio")
    assert [piece for piece, *_ in spoken] == ["あいうえおかきくけこ、", "さしすせそたちつ", "てとなにぬねの。"]
    assert all(len(ids) <= 40 - infer.TOKEN_MARGIN for _, _, ids, _ in spoken)


def test_a_text_with_nothing_to_read_or_an_unknown_voice_is_refused():
    with pytest.raises(NothingToSay):
        speak(model(), Reader(), "😀！？", "mio")
    with pytest.raises(ValueError, match="no voice"):
        speak(model(), Reader(), "あい。", "nobody")


def test_loud_audio_is_scaled_down_as_a_whole_and_quiet_audio_left_alone():
    wave = torch.tensor([0.0, 0.5, -1.077, 0.25])
    torch.testing.assert_close(limit_peak(wave), wave * (0.99 / 1.077))
    quiet = torch.tensor([0.0, 0.5, -0.98])
    assert limit_peak(quiet) is quiet


class DurationTests(unittest.TestCase):
    def test_synthesis_can_follow_given_durations(self):
        torch.manual_seed(0)
        model = ChibiTTS(small_config()).eval()
        tokens = torch.tensor([[SYMBOL_TO_ID[s] for s in SYMBOLS]])
        stress, lengths, speaker = torch.tensor([STRESS]), torch.tensor([len(SYMBOLS)]), torch.tensor([1])
        free = synthesize(model, tokens, stress, speaker, lengths, seed=3)
        same = synthesize(model, tokens, stress, speaker, lengths, seed=3, fixed_durations=free["durations"])
        torch.testing.assert_close(same["wave"], free["wave"])      # the predicted durations given back: the same audio
        durations = torch.tensor([[3, 4, 5, 4, 9, 0, 4, 10, 5, 4, 0, 6]])
        given = synthesize(model, tokens, stress, speaker, lengths, fixed_durations=durations)
        self.assertEqual(int(given["samples"][0]), int(durations.sum()) * model.config.hop)
        torch.testing.assert_close(given["durations"], durations)
