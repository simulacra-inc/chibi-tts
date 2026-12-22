<p align="center"><img src="assets/banner.png" alt="chibi-tts" width="768"></p>

<p align="center">A small Japanese speech synthesizer: text in, 24 kHz speech out, with chibi-yomi deciding the readings and accents.</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> · <a href="#install">Install</a> · <a href="#quick-start">Quick start</a> · <a href="#training">Training</a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="assets/badges/license.svg"></a>
  <img alt="Parameters: 4.5M" src="assets/badges/parameters.svg">
  <img alt="Weights: 3.1 MB int4" src="assets/badges/weights.svg">
  <a href="https://github.com/simulacra-inc/chibi-runtime"><img alt="Runs in the browser with chibi-runtime" src="assets/badges/browser.svg"></a>
  <img alt="Python 3.11 or later" src="assets/badges/python.svg">
</p>

The weights are at [simulacra-inc/chibi-tts](https://huggingface.co/simulacra-inc/chibi-tts) on Hugging Face.

## Benchmarks

A phoneme recognizer listened, without the text, to chibi-tts and to its teacher saying the 191 held-out test sentences
of the training data (103 in yamato's voice, 88 in mio's), and the phonemes it heard were compared with chibi-yomi's
reading of each sentence. The speed is that of chibi-tts with chibi-yomi, both int4, in Chrome on an Apple M5, on one
thread.

<table><tr>
<td><img src="assets/benchmarks-quality.png" alt="Phoneme error rate of chibi-tts and its teacher" width="420"></td>
<td><img src="assets/benchmarks-speed.png" alt="Times faster than real time in the browser" width="420"></td>
</tr></table>

| | yamato | mio |
|---|---|---|
| Phoneme error rate, chibi-tts | 0.43% | 0.73% |
| Phoneme error rate, teacher | 0.67% | 1.29% |
| Times faster than real time, relaxed SIMD | 103.2× | 105.4× |
| Times faster than real time, SIMD | 47.2× | 48.7× |

chibi-tts says the reading it is given, while the teacher reads the text on its own. The SIMD row is for browsers
without relaxed SIMD. In the browser the voice model takes 10.3 MB of WebAssembly memory, and chibi-yomi 11.1 MB.

## Architecture

<p align="center"><img src="assets/architecture.png" alt="From text to 24 kHz speech in chibi-tts" width="900"></p>

chibi-tts cuts text into sentences, chibi-yomi reads each one into phonemes, each with a pitch value from 0 to 3, and a
fixed rule marks the devoiced vowels. In the voice model of 4.5 million parameters, a Transformer text encoder reads the
tokens, a duration predictor gives each token its frames of 256 samples, a prosody Transformer predicts the pitch,
voicing and energy of each frame, and an acoustic Transformer follows it. From its output, a source-filter vocoder sets
two filters for every frame: one shapes a pulse train at the predicted pitch, the other shapes noise, and their sum is
the speech. The voice's embedding joins the tokens and the frames, and the three Transformers are built from one block:
self-attention with rotary positions, a depthwise convolution and a feed-forward layer.

## Requirements

- Python 3.11 or later and [uv](https://docs.astral.sh/uv/). Speaking needs PyTorch, NumPy, soundfile, safetensors and
  [chibi-yomi](https://github.com/simulacra-inc/chibi-yomi) with its checkpoint and English word dictionary; a CPU is
  enough.
- Making data and training also need the `data` extra, and either [speech.cpp](https://github.com/nyosegawa/speech.cpp)
  to run the teacher on this computer or a [Modal](https://modal.com) account (the `modal` extra). `add-voice` on a
  computer without a GPU needs [irodori-cpu](https://github.com/nyosegawa/irodori-cpu) instead of speech.cpp.

## Install

```sh
git clone https://github.com/simulacra-inc/chibi-tts.git
cd chibi-tts
uv sync
```

## Quick start

A checkpoint is a folder with `model.safetensors` and `config.json`. The same text with the same seed gives the same
samples. The released checkpoints of chibi-tts and chibi-yomi, and chibi-yomi's English word dictionary, are
downloaded with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli):

```sh
hf download simulacra-inc/chibi-tts model.safetensors config.json --local-dir chibi-tts-small
hf download simulacra-inc/chibi-yomi model.safetensors config.json --local-dir chibi-yomi-base
hf download simulacra-inc/chibi-yomi words.tsv --local-dir .
```

```python
from chibi_tts.infer import load, speak
from chibi_tts.text import reader

model = load("chibi-tts-small")
yomi = reader("chibi-yomi-base", "words.tsv")    # chibi-yomi's checkpoint and English word dictionary
wave, utterances = speak(model, yomi, "おはようございます。今日はいい天気ですね。", "yamato")   # or "mio"
```

## Command line

```sh
uv run chibi-tts speak --model chibi-tts-small --yomi chibi-yomi-base --yomi-words words.tsv \
    --voice mio --text "はじめまして。" --output hello.wav
```

The same command also has `prepare dataset`, `train`, `checkpoint`, `evaluate` and `add-voice`; `uv run chibi-tts --help`
lists them.

## Training

The teacher reads the sentences in each voice, a phoneme recognizer checks that each clip says its text, and the clips
that pass get their features and annotations. The published model learned from 16,144 clips of two voices; `train`
runs 100,000 steps, about 3.8 hours on one L40S. With `--modal`, `prepare dataset`, `train` and `add-voice` run on Modal
instead of this computer.

```sh
uv sync --extra data --extra modal
uv run chibi-tts prepare dataset --texts texts.jsonl --voice a=a.wav --voice b=b.wav \
    --yomi chibi-yomi-base --yomi-words words.tsv --output data/ab
uv run chibi-tts train --train data/ab/annotations/train.jsonl --validation data/ab/annotations/validation.jsonl \
    --output runs/ab --voices a,b --identity identity.json
uv run chibi-tts checkpoint runs/ab/last.pt runs/ab/model
```

`add-voice` adds a voice from 10 to 30 seconds of one speaker's recording that you may use: the teacher reads 700
sentences of the corpus in that voice, and the model learns it with clips of its own voices mixed in.
`--stop-after reference` stops after two sentences in the new voice, so that you can listen to it first.

`--base` is the folder of the model that gets the voice: its training state `last.pt`, its checkpoint `model/` and
clips of its own voices under `replay/`. The published model's is in its Hugging Face repository, 450 MB:

```sh
uv run hf download simulacra-inc/chibi-tts --include "base/*" --local-dir .
uv run chibi-tts add-voice --voice me --reference me.wav --base base/ --work work/me \
    --yomi chibi-yomi-base --yomi-words words.tsv
```

On a computer without a GPU, `--teacher irodori-cpu` has
[irodori-cpu](https://github.com/nyosegawa/irodori-cpu) read the sentences on the CPU with
Irodori-TTS v5-Small-MF at 4 steps, a faster model than the default teacher. irodori-cpu also fetches the model and
makes the voice file, so speech.cpp is not needed. On a 4-vCPU AMD EPYC 9B45 it speaks 2.7 seconds of speech per
second (irodori-cpu's README, 2026-12-13); `--teacher-precision int8` is about 2.7 times as fast on a CPU with
AVX512_VNNI. `--teacher-threads` sets its threads, and where the CPU time is capped below the CPUs the system reports,
fewer threads run faster.

To run a model you trained, or one with a voice you added, in the browser, convert it and load it with
[chibi-runtime](https://github.com/simulacra-inc/chibi-runtime#your-own-model).

## Acknowledgements

- The code began from [tiny-voca](https://github.com/n4ze3m/tiny-voca) (Apache-2.0) by Muhammed Nazeem (n4ze3m).
- The sentences the teacher reads (`src/chibi_tts/corpus/`) are synthetic data an LLM wrote for this project, under
  CC0 1.0.
- The teacher's speech comes from [Irodori-TTS v4.1-Small](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small) and
  its codec [Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim) by Aratako
  (MIT); the official output carries a SilentCipher watermark.
- [japanese-hubert-base-phoneme-ctc-v4](https://huggingface.co/prj-beatrice/japanese-hubert-base-phoneme-ctc-v4)
  (Apache-2.0) checks and aligns the clips, [torchfcpe](https://github.com/CNChTu/FCPE) (MIT) tracks their pitch, and
  [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) (Apache-2.0) checked them a second time for misread
  words.
- The readings and accents of the training sentences come from [Haqumei](https://github.com/o24s/haqumei) 0.12.4
  (Apache-2.0; its dictionaries naist-jdic, UniDic and Open JTalk are under BSD-3-Clause).

## License

The code and the weights are under the Apache License 2.0 ([LICENSE](LICENSE)).
