"""The official Irodori-TTS on Modal: a voice's reference latent, and teacher speech with the official
length check run on whole batches. Run inside an Irodori-TTS checkout's environment, from its root:

    python irodori.py reference --audio me.wav --out voices/me
    python irodori.py speak --jobs jobs.jsonl --out data/x/teacher

The length check: a first pass often predicts a longer duration than the text needs, and Irodori fills
the rest with words that are not in the text. The pointer heads of the first layer show where the
reading ended, and the clip is made again at that length with the same seed. The official version
reads the first request of a call only; here the same heads are read for every request of a batch, and
the official functions decide each clip's length.
"""
import argparse
import dataclasses
import json
import math
import sys
import time
from pathlib import Path

import soundfile as sf
import torch
import torchaudio

sys.path.insert(0, str(Path.cwd()))
import infer  # noqa: E402  the checkout's infer.py
from irodori_tts import length_check as lc  # noqa: E402
from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest, _load_audio  # noqa: E402

TEACHER = "Aratako/Irodori-TTS-v4.1-Small"
PEAK = 0.95
BATCH = 8


class BatchPointerRecorder:
    """Like ``length_check.PointerRecorder``, for the first ``rows`` rows of every call."""

    def __init__(self, model, rows):
        self.rows = rows
        self.pointer = None  # (rows, frames) of the last call
        self.text_len = None  # (rows,)
        self.calls = 0
        self.handle = model.blocks[lc.POINTER_LAYER].attention.register_forward_pre_hook(self._hook, with_kwargs=True)

    def close(self):
        self.handle.remove()

    @torch.no_grad()
    def _hook(self, mod, args, kwargs):
        n = self.rows
        x = kwargs["x"][:n]
        seq_len = x.shape[1]
        q = mod.wq(x).reshape(n, seq_len, mod.heads, mod.head_dim)
        q = mod._apply_rotary_half(mod.q_norm(q), kwargs["freqs_cis"][:seq_len])
        context_kv = kwargs.get("context_kv")
        if context_kv is not None:
            k_text = context_kv[0][:n]
        else:
            text = kwargs["text_context"][:n]
            k_text = mod.k_norm(mod.wk_text(text).reshape(n, text.shape[1], mod.heads, mod.head_dim))
        mask = kwargs.get("text_mask")
        valid = (mask[:n].bool() if mask is not None
                 else torch.ones((n, k_text.shape[1]), dtype=torch.bool, device=x.device))
        heads = list(lc.POINTER_HEADS)
        logits = torch.einsum("bshd,bthd->bhst", q[:, :, heads].float(), k_text[:, :, heads].float())
        logits = logits.masked_fill(~valid[:, None, None, :], float("-inf"))
        self.pointer = logits.argmax(-1).amax(1)
        self.text_len = valid.sum(1)
        self.calls += 1


def _run(runtime, requests, on_finish, on_tokens=None):
    """synthesize_batch with the pointer recorded. ``on_finish(index, plan, recorder)`` runs before each
    request is decoded; when it returns False the request is not decoded and its result is None."""
    recorder = BatchPointerRecorder(runtime.model, len(requests))
    finish, tokens = runtime._finish_request, runtime._duration_tokens
    order = iter(range(len(requests)))

    def finish_or_skip(plan, z_rows, **kwargs):
        index = next(order)
        return finish(plan, z_rows, **kwargs) if on_finish(index, plan, recorder) else None

    def keep_tokens(ids, mask, token_frames):
        result = tokens(ids, mask, token_frames)
        if on_tokens is not None:
            on_tokens(result)
        return result

    runtime._finish_request, runtime._duration_tokens = finish_or_skip, keep_tokens
    try:
        return runtime.synthesize_batch(requests)
    finally:
        del runtime._finish_request, runtime._duration_tokens
        recorder.close()


def supported(runtime, requests):
    return lc.supported(runtime.model_cfg) and all(
        r.seconds is None and r.seed is not None and lc.single_call_per_step(r)
        and int(getattr(r, "num_candidates", 1) or 1) == 1 for r in requests)


def synthesize_batch(runtime, requests):
    """Returns ``[(result, info)]`` in request order, with ``info`` as the official ``synthesize`` gives it."""
    if not supported(runtime, requests):
        return [(r, {"length_check": "skipped"}) for r in runtime.synthesize_batch(requests)]
    fps = int(runtime.codec.sample_rate) / int(runtime.codec.model.hop_length)
    patch = int(runtime.model_cfg.latent_patch_size)
    count = len(requests)
    results, infos, tokens = [None] * count, [{"length_check": "skipped"} for _ in range(count)], []
    first_frames, frames = {}, {}

    # The runtime predicts every request's duration before sampling, in request order.
    def first_finish(i, plan, rec):
        if rec.pointer is None:
            return True
        steps = int(plan.patched_steps)
        text_len = int(rec.text_len[i])
        token_info = tokens[i] if i < len(tokens) and len(tokens[i].get("frames") or ()) == text_len else None
        estimate = lc.estimated_frames(rec.pointer[i, :steps], text_len, patch, fps, requests[i].text, token_info)
        first_frames[i] = steps * patch
        if estimate is None or estimate >= first_frames[i] * (1 - lc.RESYNTH_SHRINK):
            infos[i] = {"length_check": "kept", "first_frames": first_frames[i], "estimated_frames": estimate}
            return True
        frames[i] = estimate
        infos[i] = {"length_check": "resynthesized", "first_frames": first_frames[i], "estimated_frames": estimate}
        return False

    for i, result in enumerate(_run(runtime, requests, first_finish, tokens.append)):
        results[i] = result
    punct = {i: lc.last_token_is_punct(requests[i].text, tokens[i] if i < len(tokens) else None) for i in frames}

    fallback = []
    pending = sorted(frames)
    for attempt in range(1 + lc.RETRIES):
        if not pending:
            break
        reached = {}

        def second_finish(j, plan, rec, pending=pending, reached=reached):
            i = pending[j]
            steps = int(plan.patched_steps)
            reached[i] = lc.reading_end(rec.pointer[j, :steps], int(rec.text_len[j]), punct[i]) is not None
            return reached[i]

        batch = [dataclasses.replace(requests[i], seconds=frames[i] / fps) for i in pending]
        retry = []
        for i, result in zip(pending, _run(runtime, batch, second_finish)):
            if reached[i]:
                results[i] = result
                if attempt:
                    infos[i]["retries"] = attempt
                continue
            longer = int(math.ceil(frames[i] * lc.RETRY_GROWTH))
            if attempt < lc.RETRIES and longer < first_frames[i] * (1 - lc.MIN_SHRINK):
                frames[i] = infos[i]["estimated_frames"] = longer
                retry.append(i)
            else:
                fallback.append(i)
        pending = retry
    fallback += pending

    if fallback:
        for i, result in zip(fallback, runtime.synthesize_batch([requests[i] for i in fallback])):
            results[i] = result
            infos[i]["length_check"] = "fallback"
    return list(zip(results, infos))


def runtime():
    checkpoint = infer._resolve_checkpoint_path(argparse.Namespace(checkpoint=None, hf_checkpoint=TEACHER))
    return checkpoint, InferenceRuntime.from_key(RuntimeKey(
        checkpoint=checkpoint, model_device="cuda", codec_repo="Aratako/Semantic-DACVAE-Japanese-32dim",
        model_precision="fp32", codec_device="cuda", codec_precision="fp32",
        codec_deterministic_encode=True, codec_deterministic_decode=True,
        compile_model=False, compile_dynamic=False, split_rare_tokens=True))


def reference(args):
    """``<out>/official_latent.pt`` (T, 32) from the recordings, encoded as Irodori encodes ``--ref-wav``."""
    _, model = runtime()
    loaded = [_load_audio(str(path)) for path in args.audio]
    rate = int(loaded[0][1])
    wav = torch.cat([w if int(r) == rate else torchaudio.functional.resample(w, int(r), rate) for w, r in loaded], dim=-1)
    latent = model.codec.encode_waveform(wav.unsqueeze(0), sample_rate=rate, normalize_db=-16.0, ensure_max=True).cpu()[0]
    if latent.ndim != 2 or latent.shape[1] != 32:
        raise SystemExit(f"expected a (T, 32) latent, got {tuple(latent.shape)}")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(latent.contiguous(), args.out / "official_latent.pt")
    print(f"[latent] {tuple(latent.shape)} from {wav.shape[-1] / rate:.1f}s of audio", flush=True)


def speak(args):
    """Speak the jobs (id, text, voice_id, seed, latent, ...) into wav48/, wav24/ and manifest.jsonl of ``--out``."""
    checkpoint, model = runtime()
    revision = Path(checkpoint).parent.name
    out = args.out
    (out / "wav48").mkdir(parents=True, exist_ok=True)
    (out / "wav24").mkdir(parents=True, exist_ok=True)
    jobs = [json.loads(line) for line in args.jobs.read_text(encoding="utf-8").splitlines() if line.strip()]
    jobs.sort(key=lambda job: len(job["text"]))
    with (out / "manifest.jsonl").open("a", encoding="utf-8") as stream:
        for start in range(0, len(jobs), BATCH):
            group = jobs[start:start + BATCH]
            requests = [SamplingRequest(text=job["text"], caption=None, ref_latent=job["latent"], seed=job["seed"]) for job in group]
            began = time.perf_counter()
            if len(requests) == 1:
                result, _ = lc.synthesize(model, requests[0])
                results = [result]
            else:
                results = [result for result, _ in synthesize_batch(model, requests)]
            elapsed = time.perf_counter() - began
            for job, result in zip(group, results):
                audio = result.audio.detach().float().cpu().reshape(1, -1)
                rate = int(result.sample_rate)
                sf.write(out / "wav48" / f"{job['id']}.wav", audio[0].numpy(), rate, subtype="PCM_16")
                a24 = torchaudio.functional.resample(audio, rate, 24000)
                peak = float(a24.abs().max())
                if peak > 0:
                    a24 = a24 * (PEAK / peak)
                sf.write(out / "wav24" / f"{job['id']}.wav", a24[0].numpy(), 24000, subtype="PCM_16")
                row = {**{k: v for k, v in job.items() if k != "latent"}, "audio": f"wav24/{job['id']}.wav",
                       "teacher_model": f"{TEACHER}@{revision}", "seconds": round(a24.shape[-1] / 24000, 3)}
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"[speak] {len(group)} clips in {elapsed:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    making = commands.add_parser("reference")
    making.add_argument("--audio", type=Path, action="append", required=True)
    making.add_argument("--out", type=Path, required=True)
    speaking = commands.add_parser("speak")
    speaking.add_argument("--jobs", type=Path, required=True)
    speaking.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    (reference if args.command == "reference" else speak)(args)


if __name__ == "__main__":
    main()
