---
license: apache-2.0
language:
- ja
pipeline_tag: text-to-speech
library_name: chibi-tts
tags:
- speech-synthesis
- transformer
- source-filter
- browser
---

# chibi-tts

A small Japanese speech synthesizer, 4.5M parameters: text in, 24 kHz speech out, in two voices, yamato and mio.
[chibi-yomi](https://huggingface.co/simulacra-inc/chibi-yomi) decides the readings and accents, and the voice model
learned from the speech of a larger model, Irodori-TTS v4.1-Small. The code and the training are in
[simulacra-inc/chibi-tts](https://github.com/simulacra-inc/chibi-tts).

## Files

| File | What it is |
|---|---|
| `model.safetensors`, `config.json` | The checkpoint for the `chibi_tts` Python package, float32 (18.2 MB) |
| `chibi-runtime/chibi-tts-int8.gguf` | For [chibi-runtime](https://github.com/simulacra-inc/chibi-runtime) in the browser, int8 weights (5.1 MB) |
| `chibi-runtime/chibi-tts-int4.gguf` | The same with int4 weights (3.1 MB) |
| `base/` | What `chibi-tts add-voice` starts from: the training state `last.pt` (87.1 MB), the checkpoint again under `model/`, and 1,120 of the training clips under `replay/` (344 MB) |

The GGUF files run only with chibi-runtime. Reading text also needs chibi-yomi's checkpoint and English word
dictionary, from [simulacra-inc/chibi-yomi](https://huggingface.co/simulacra-inc/chibi-yomi).

## Use

In Python, with the packages of the GitHub repositories:

```sh
pip install git+https://github.com/simulacra-inc/chibi-yomi git+https://github.com/simulacra-inc/chibi-tts
hf download simulacra-inc/chibi-tts model.safetensors config.json --local-dir chibi-tts
hf download simulacra-inc/chibi-yomi model.safetensors config.json words.tsv --local-dir chibi-yomi
```

```python
import soundfile
import chibi_tts
from chibi_tts.text import reader

model = chibi_tts.load("chibi-tts")
yomi = reader("chibi-yomi", "chibi-yomi/words.tsv")   # chibi-yomi's checkpoint and English word dictionary
wave, utterances = chibi_tts.speak(model, yomi, "今日はいい天気ですね。", "yamato")   # or "mio"
soundfile.write("hello.wav", wave.numpy(), 24000)
```

In the browser, with the npm package [chibi-runtime](https://www.npmjs.com/package/chibi-runtime), which fetches the
int4 files of this repository and of chibi-yomi and keeps them in the browser's cache:

```js
import { load } from "chibi-runtime/tts";

const speaker = await load("chibi-tts");                     // reads the text with chibi-yomi
const { audio, sampleRate } = speaker.speak("今日はいい天気ですね。", { voice: "mio" });
```

To add a voice from a recording, `chibi-tts add-voice` of the
[GitHub repository](https://github.com/simulacra-inc/chibi-tts#training) starts from the files under `base/`:

```sh
hf download simulacra-inc/chibi-tts --include "base/*" --local-dir .
```

## Benchmarks

A phoneme recognizer listened, without the text, to the 191 held-out test sentences of the training data, and the
phonemes it heard were compared with chibi-yomi's reading of each sentence:

| Phoneme error rate | yamato | mio |
|---|---:|---:|
| chibi-tts | 0.43% | 0.73% |
| [Irodori-TTS v4.1-Small](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small), the teacher | 0.67% | 1.29% |

chibi-tts says the reading it is given, while the teacher reads the text on its own. In Chrome on an Apple M5,
chibi-runtime reads text with chibi-yomi and speaks it 103.2 (yamato) and 105.4 (mio) times faster than real time.

## Training data

- The sentences the teacher read are synthetic data an LLM wrote for this project (CC0 1.0).
- Every training clip is speech of [Irodori-TTS v4.1-Small](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small) and
  its codec [Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim) by Aratako
  (MIT), in the voices yamato and mio, designed from text captions. The official output of Irodori-TTS carries a
  SilentCipher watermark.
- [japanese-hubert-base-phoneme-ctc-v4](https://huggingface.co/prj-beatrice/japanese-hubert-base-phoneme-ctc-v4)
  (Apache-2.0) checked that each clip says its text and aligned its phonemes, [torchfcpe](https://github.com/CNChTu/FCPE)
  (MIT) tracked the pitch, and [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) (Apache-2.0) checked the
  clips a second time for misread words.
- [Haqumei](https://github.com/o24s/haqumei) 0.12.4 (Apache-2.0; its dictionaries naist-jdic, UniDic and Open JTalk are
  BSD-3-Clause) gave the readings and accents of the training sentences.

## License

The weights, the files under `base/` and the code are under the Apache License 2.0. The code began from
[tiny-voca](https://github.com/n4ze3m/tiny-voca) (Apache-2.0) by Muhammed Nazeem (n4ze3m).
