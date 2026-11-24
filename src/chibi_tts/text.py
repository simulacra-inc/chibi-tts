"""What the model reads, and the text processing around it.

The model reads layer 1 of layout ja-l1-1, which chibi-yomi writes: phoneme symbols with one pitch value each, 0 for
symbols that are not phonemes, 1 low, 2 high and 3 high with a fall after it. Accent phrase boundaries are ``<sp>``;
pauses, question and exclamation ends and the utterance edges are symbols of their own. Before the model reads layer 1,
vowels are devoiced by rule ``devoice-v2`` (``devoice``).

Text is read a sentence at a time (``sentences``); a sentence too long for one utterance is cut (``shorter``).
"""
import re

LAYOUT = "ja-l1-1"
DEVOICE = "devoice-v2"
PITCH_VALUES = 4
LOW, HIGH, FALL = 1, 2, 3

PAD, BOS, EOS, SP, UNK = "<pad>", "<bos>", "<eos>", "<sp>", "<unk>"
PUNCTUATION = ("_", "?", "!")
VOWELS = ("a", "i", "u", "e", "o")
DEVOICED = ("A", "I", "U", "E", "O")
CONSONANTS = ("k", "g", "s", "z", "t", "d", "n", "h", "b", "p", "m", "y", "r", "w", "f", "j", "v",
              "N", "cl", "sh", "ch", "ts", "ky", "gy", "hy", "by", "py", "my", "ny", "ry", "fy", "ty", "dy",
              "kw", "gw")
PHONES = VOWELS + DEVOICED + CONSONANTS
# The order is the ids of every checkpoint of the layout.
SYMBOLS = (PAD, BOS, EOS, SP, UNK) + PUNCTUATION + PHONES
SYMBOL_TO_ID = {symbol: index for index, symbol in enumerate(SYMBOLS)}
PHONE_SET = frozenset(PHONES)
PHONE_IDS = frozenset(SYMBOL_TO_ID[p] for p in PHONES) | {SYMBOL_TO_ID[UNK]}
VOWEL_SET = frozenset(VOWELS)
MORA_END = VOWEL_SET | frozenset(DEVOICED) | {"N", "cl"}
VOICELESS_ONSETS = frozenset(("k", "s", "t", "h", "p", "f", "sh", "ch", "ts", "ky", "hy", "py", "fy", "ty", "kw"))
FRICATIVES = frozenset(("s", "sh", "h", "f", "hy", "fy"))
FINAL = ("_", "?", "!", EOS)
# Layer 1 has no devoiced vowels and no <unk>: the rule adds the first, and no front end of the layout writes the second.
LAYER1_SYMBOLS = frozenset(SYMBOLS) - frozenset(DEVOICED) - {PAD, UNK}


def identity():
    """What a model reads, as checkpoints and annotations record it."""
    return {"layout": LAYOUT, "devoice": DEVOICE, "symbols": list(SYMBOLS), "pitch_values": PITCH_VALUES}


def annotation_identity():
    """``identity`` as annotation rows record it (they were written before ``pitch_values`` was recorded)."""
    return {"layout": LAYOUT, "devoice": DEVOICE, "symbols": list(SYMBOLS)}


def _moras(symbols, stress):
    """[(onset consonants, index of the symbol that ends the mora, its pitch, the boundary after it)]."""
    moras, onset = [], []
    for i, s in enumerate(symbols):
        if s in (SP,) + PUNCTUATION + (EOS,):
            if moras and moras[-1][3] in ("", SP):
                moras[-1][3] = s
            continue
        if s in MORA_END:
            moras.append([onset, i, stress[i], ""])
            onset = []
        elif s in PHONE_SET:
            onset.append(s)
    return moras


def devoice(symbols, stress):
    """Layer-1 symbols with ``i`` and ``u`` devoiced by rule ``devoice-v2`` (``I``, ``U``).

    A vowel is a candidate when it is ``i`` or ``u`` after a voiceless consonant. Inside a sentence it is devoiced when
    the next mora starts with a voiceless consonant (not ``cl``), it is not a nucleus (pitch 3) and the mora before it
    was not devoiced; of two candidates in a row before a fricative the second is devoiced instead. Before a pause or
    the end only ``su`` is devoiced (です, ます). Measured in November 2026: it agrees with Haqumei's own devoicing on
    98.4% of candidate vowels and predicts the devoicing heard in the training speech as well as Haqumei does."""
    moras = _moras(symbols, stress)
    out = list(symbols)
    done = [False] * len(moras)

    def candidate(m):
        return out[m[1]] in ("i", "u") and bool(m[0]) and m[0][-1] in VOICELESS_ONSETS

    def can_go(k):
        onset, end, pitch, after = moras[k]
        if after in FINAL or k + 1 == len(moras):
            return onset[-1] == "s" and out[end] == "u"
        nxt = moras[k + 1]
        return pitch != FALL and symbols[nxt[1]] != "cl" and bool(nxt[0]) and nxt[0][0] in VOICELESS_ONSETS

    k = 0
    while k < len(moras):
        if not candidate(moras[k]) or (k and done[k - 1]) or not can_go(k):
            k += 1
            continue
        nxt = moras[k + 1] if k + 1 < len(moras) else None
        if (nxt is not None and moras[k][3] not in FINAL and nxt[0][0] in FRICATIVES and candidate(nxt)
                and can_go(k + 1)):
            done[k + 1] = True
            k += 2
            continue
        done[k] = True
        k += 1
    for (_, end, _, _), d in zip(moras, done):
        if d:
            out[end] = out[end].upper()
    return tuple(out)


def model_input(symbols, pitch):
    """Layer 1 -> ``(symbols, ids, stress)`` as the model reads them: devoiced by rule, pitch values as they are."""
    symbols, pitch = tuple(symbols), tuple(int(p) for p in pitch)
    if len(symbols) != len(pitch):
        raise ValueError(f"{len(symbols)} symbols and {len(pitch)} pitch values")
    strange = sorted(set(symbols) - LAYER1_SYMBOLS)
    if strange:
        raise ValueError(f"not symbols of layer 1 of {LAYOUT}: {strange}")
    if symbols[0] != BOS or symbols[-1] != EOS or not any(s in PHONE_SET for s in symbols):
        raise ValueError("layer 1 runs from <bos> to <eos> with phonemes between")
    if any(not 0 <= p < PITCH_VALUES or (p > 0) != (s in PHONE_SET) for s, p in zip(symbols, pitch)):
        raise ValueError("every phoneme has a pitch value from 1 to 3 and every other symbol 0")
    devoiced = devoice(symbols, pitch)
    return devoiced, tuple(SYMBOL_TO_ID[s] for s in devoiced), pitch


def reader(folder, words, device="cpu"):
    """chibi-yomi's reader: the checkpoint ``folder`` with the English word dictionary ``words``."""
    import chibi_yomi
    loaded = chibi_yomi.load(folder, device=device)
    loaded.set_dictionary(words)
    return loaded


def read(reader, text):
    """``text`` read by chibi-yomi ``reader`` as layer 1, ``(symbols, pitch)``, or None when it has nothing to read."""
    from chibi_yomi import NothingToRead
    try:
        reading = reader.read(text)
    except NothingToRead:
        return None
    return tuple(reading.symbols), tuple(reading.pitch)


def reading(reader, text):
    """The phonemes of ``text`` without pauses or accents, for comparing what is said with what is written."""
    layer = read(reader, text)
    return [s for s in layer[0] if s in PHONE_SET] if layer else []


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def phoneme_error_rate(reader, script, transcript):
    """Edit distance between the readings of ``script`` and ``transcript``, per phoneme of the script."""
    truth = reading(reader, script)
    return edit_distance(truth, reading(reader, transcript)) / max(len(truth), 1)


# JavaScript's \s, which the browser splits by; Python's also takes U+001C-U+001F and U+0085.
_JS_SPACE = "\t\n\x0b\x0c\r \xa0  -     　﻿"
_SPACE = re.compile(f"[{_JS_SPACE}]+")
_ENDS = "。．！？!?…"
_OPENING = "「『（(【〈《“‘"
_CLOSING = "」』）)】〉》\"'”’"
_CLAUSE_END = re.compile(r"(?<=[、，,；;：:])")
_TEXT_END = re.compile(f"[{_JS_SPACE}]+$")


def _decimal_point(chars, i):
    """``chars[i]`` is a full-width ． between two digits (１．５)."""
    return chars[i] == "．" and 0 < i < len(chars) - 1 and chars[i - 1].isdecimal() and chars[i + 1].isdecimal()


def sentences(text):
    """The sentences of ``text``. A sentence ends after 。！？ (or ． ! ? …) outside brackets, with the closing brackets and
    marks right after it, and at a line break. Parts without a letter or digit join the sentence before them."""
    parts = []
    for line in re.split(r"[\r\n]+", text):
        chars = list(_SPACE.sub(" ", line).strip(" "))
        current, depth, ended = "", 0, False
        for i, char in enumerate(chars):
            if ended and (char in _CLOSING or char in _ENDS):
                parts[-1] += char
                continue
            ended = False
            current += char
            if char in _OPENING:
                depth += 1
            elif char in _CLOSING and depth:
                depth -= 1
            elif char in _ENDS and not depth and not _decimal_point(chars, i):
                parts.append(current)
                current, ended = "", True
        if current.strip(" "):
            parts.append(current)
    merged = []
    for part in parts:
        if merged and not any(char.isalnum() for char in part):
            merged[-1] += part
        else:
            merged.append(part)
    return [part.strip(" ") for part in merged if any(char.isalnum() for char in part)]


def finished(text):
    """``text`` with 。 added when it ends without a final mark; without one the voice breaks off instead of falling."""
    body = _TEXT_END.sub("", text)
    if not body:
        return text
    marked = body.rstrip(_CLOSING)[-1:] in tuple(_ENDS + "、，,")
    return text if marked else body + "。"


def shorter(text):
    """``text`` cut after 、 and the like, else in two halves; ``[]`` for a single character."""
    pieces = [piece for piece in _CLAUSE_END.split(text) if piece]
    if len(pieces) > 1:
        return pieces
    if len(text) < 2:
        return []
    half = (len(text) + 1) // 2
    return [text[:half], text[half:]]
