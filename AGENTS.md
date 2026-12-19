# AGENTS.md

chibi-tts is a small Japanese speech synthesizer: text to 24 kHz audio, with chibi-yomi deciding readings and accents.
It trains the model and gives simulacra-inc/chibi-runtime checkpoints and the Python package that is the reference for
what the model computes; chibi-runtime converts the checkpoints to GGUF and runs them in the browser. Nothing of GGUF,
wasm or the browser belongs here.

## Layout

- `src/chibi_tts/`: `config.py` holds the checkpoint's settings and reads and writes a checkpoint, `model.py` the
  network, `infer.py` `load(folder)` and the computation from text to audio, stage by stage, which chibi-runtime dumps
  as its reference; `text.py` and `audio.py` the model's own text and audio processing; `data.py` the training data as
  `train.py` and `evaluate.py` read it; `losses.py` what training minimizes; `voice.py` add-voice; `cli.py` the one
  command `chibi-tts`; `modal/` the Modal app and the official teacher there; `corpus/` the teacher's sentences (CC0).
- `src/chibi_tts/prepare/`: the steps that make training data, a module each: `teacher.py` (the teacher and its
  check; speech.cpp on the GPU, or irodori-cpu on the CPU for `add-voice --teacher irodori-cpu`),
  `features.py`, `align.py`, `annotate.py`, and `dataset.py` (the steps in order).
- chibi-yomi, a uv Git dependency, reads every text; a command that reads text takes its checkpoint folder and its
  English word dictionary (`--yomi`, `--yomi-words`).
- `tests/`: `conftest.py` and a `test_<module>.py` per module. Data, runs, checkpoints and audio stay out of Git.
- `assets/`: the README's images. The scripts that draw its figures are kept outside the repository.
- `huggingface/README.md`: the card of the Hugging Face repository.

## Checkpoints

- A checkpoint is a folder: `model.safetensors`, float32 under the names `model.py` gives, and `config.json` with
  `format`, `model`, `name`, `version`, `license`, `source` (this repository and the commit), `data` (the credits of the
  training data) and every constant the computation uses. Nothing is filled in from a default.
- A change of a parameter's name or shape, or of a key's meaning, raises `format`.

## Code

- Comments are English, few, and say only what the code cannot: a quirk and the failure it causes, a measured value with
  its condition and date, a constraint, or why the simpler way was rejected.
- A file approaching 500 lines calls for a review of its responsibilities; split it along a coherent part.
- No fallback: fail loudly rather than degrade silently.
- A failing test points to a defect; no test fails on a deliberate change of wording, a name or a configured value.
- Training longer than about 15 minutes runs on Modal.

## Publishing

- The Hugging Face repository simulacra-inc/chibi-tts holds the released checkpoint, `runs/chibi-tts-small`, at its top
  with `huggingface/README.md` as its card. chibi-runtime adds its GGUF files under `chibi-runtime/`; speech.cpp's files
  go to a repository of their own, simulacra-inc/chibi-tts-GGUF, since its catalog takes only GGUF files at a
  repository's top.
- A release is the version of `pyproject.toml`, tagged `v<version>` here and on Hugging Face when its files are uploaded:

  ```sh
  hf upload simulacra-inc/chibi-tts runs/chibi-tts-small . --include model.safetensors --include config.json
  hf upload simulacra-inc/chibi-tts huggingface/README.md README.md
  hf repos tag create simulacra-inc/chibi-tts v0.1.0
  git tag v0.1.0 && git push origin v0.1.0
  ```
- `base/` there is what `add-voice` starts from for the released checkpoint: `last.pt` and `replay/` of
  `runs/bases/main-l1` with the released checkpoint as `model/`, put together in one folder and uploaded. The base's own
  `model/config.json` names the earlier repository it was converted from, and stays here.

  ```sh
  hf upload simulacra-inc/chibi-tts runs/upload/base base
  ```

## Workflow

- `uv run pytest` before committing. Commit to main as the work goes, with one English sentence in the imperative and a
  body that says what and why.
- No docs/: this file and a short README.md are the documentation.
- The code came over from an earlier version only as this layout needs it. Its final checkpoint and add-voice base were
  converted to this form and give the same outputs; no code here reads the old forms.
