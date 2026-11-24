import pytest

from chibi_tts.text import (FALL, HIGH, LOW, SYMBOL_TO_ID, SYMBOLS, devoice, finished, model_input, read, reading, sentences,
                            shorter)
from conftest import Reader, layer1


def devoiced(spec):
    symbols, pitch = layer1(spec)
    return [s for s in devoice(symbols, pitch) if s in ("I", "U", "i", "u")]


def test_the_devoicing_rule():
    assert devoiced("k:1 i:1 t:2 a:2") == ["I"]                       # き before t
    assert devoiced("k:3 i:3 t:1 a:1") == ["i"]                       # a nucleus is not devoiced
    assert devoiced("k:1 i:1 g:2 a:2") == ["i"]                       # not before a voiced consonant
    assert devoiced("g:1 i:1 t:2 a:2") == ["i"]                       # not after one
    assert devoiced("k:1 i:1 cl:2 t:2 o:2") == ["i"]                  # not before っ
    assert devoiced("d:1 e:2 s:2 u:2 _") == ["U"]                     # す before a pause: です
    assert devoiced("d:1 e:2 s:2 u:2") == ["U"]                       # and at the end
    assert devoiced("a:1 k:2 i:2 _") == ["i"]                         # only す at the end
    assert devoiced("k:1 i:1 k:2 u:2 t:2 a:2") == ["I", "u"]          # not twice in a row
    assert devoiced("ch:1 i:1 sh:2 i:2 k:2 a:2") == ["i", "I"]        # two before a fricative: the second
    assert devoiced("k:1 i:1 # t:2 a:2") == ["I"]                     # across a phrase boundary


def test_the_model_reads_layer_1_devoiced_with_the_pitch_values_kept():
    symbols, ids, stress = model_input(*layer1("h:3 a:3 sh:1 i:1 # k:1 i:1 t:2 a:2 _"))
    assert symbols == ("<bos>", "h", "a", "sh", "I", "<sp>", "k", "i", "t", "a", "_", "<eos>")
    assert ids == tuple(SYMBOL_TO_ID[s] for s in symbols)
    assert stress == (0, FALL, FALL, LOW, LOW, 0, LOW, LOW, HIGH, HIGH, 0, 0)
    assert SYMBOLS[0] == "<pad>" and len(set(SYMBOLS)) == len(SYMBOLS)


@pytest.mark.parametrize("layer", [
    (("<bos>", "k", "A", "<eos>"), (0, 1, 1, 0)),           # devoicing is the rule's, not the front end's
    (("<bos>", "<unk>", "a", "<eos>"), (0, 1, 1, 0)),       # no symbol for an unknown sound
    (("<bos>", "x", "a", "<eos>"), (0, 1, 1, 0)),           # not a symbol at all
    (("<bos>", "a", "<eos>"), (0, 4, 0)),                   # no pitch value 4
    (("<bos>", "a", "<eos>"), (0, 0, 0)),                   # a phoneme without pitch
    (("<bos>", "<sp>", "<eos>"), (0, 0, 0)),                # nothing to say
    (("<bos>", "a", "<eos>"), (0, 1)),
    (("a", "<eos>"), (1, 0)),
])
def test_what_is_not_layer_1_is_refused(layer):
    with pytest.raises(ValueError):
        model_input(*layer)


def test_a_text_with_nothing_to_read_gives_no_layer_but_other_errors_pass():
    reader = Reader()
    assert read(reader, "😀") is None
    assert reading(reader, "😀") == []
    assert read(reader, "あい") == (("<bos>", "k", "a", "k", "a", "_", "<eos>"), (0, 1, 1, 2, 2, 0, 0))

    class Broken:
        def read(self, text):
            raise ValueError("the model is broken")
    with pytest.raises(ValueError, match="broken"):
        read(Broken(), "あい")


SENTENCES = (
    ("一つ目。二つ目！三つ目？", ["一つ目。", "二つ目！", "三つ目？"]),
    ("彼は「行こう。」と言った。次。", ["彼は「行こう。」と言った。", "次。"]),        # inside brackets no sentence ends
    ("本当？！そう。", ["本当？！", "そう。"]),
    ("行こう！」次。", ["行こう！」", "次。"]),
    ("一行目\n二行目", ["一行目", "二行目"]),
    ("……！！！ こんにちは。🙂", ["こんにちは。🙂"]),                                  # nothing to read in "……！！！"
    ("１．５倍です。円周率は３．１４です。", ["１．５倍です。", "円周率は３．１４です。"]),   # a decimal point ends nothing
    ("   ", []),
)


@pytest.mark.parametrize("text, expected", SENTENCES)
def test_sentences(text, expected):
    assert sentences(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("こんにちは", "こんにちは。"), ("こんにちは \n", "こんにちは。"), ("一つ目。二つ目", "一つ目。二つ目。"),
    ("彼は「はい」と言った", "彼は「はい」と言った。"), ("またね🙂", "またね🙂。"),
    ("こんにちは。", "こんにちは。"), ("本当？！", "本当？！"), ("待って…", "待って…"), ("ええと、", "ええと、"),
    ("「行こう！」", "「行こう！」"), ("", "")])
def test_a_text_that_ends_without_a_mark_gets_a_full_stop(text, expected):
    assert finished(text) == expected


def test_shorter_pieces():
    assert shorter("一つ目、二つ目；三つ目：四つ目，五つ目") == ["一つ目、", "二つ目；", "三つ目：", "四つ目，", "五つ目"]
    assert shorter("あいうえお") == ["あいう", "えお"]
    assert shorter("𠮷野家") == ["𠮷野", "家"]
    assert shorter("あ") == []
