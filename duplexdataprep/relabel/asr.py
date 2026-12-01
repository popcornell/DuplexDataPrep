"""Stages 2-3: Nemotron 3.5 Transcribe (primary) and Granite Speech 5.0 2B (cross-check).

Both read `segments.jsonl` + the 16 kHz copies of the `asr` audio variant and append to
`hyp_nemotron_<prompt>.jsonl` / `hyp_granite.jsonl` ({id, text[, error]}).
Resumable: ids already present are skipped. One GPU each.

Nemotron runs behind a local vLLM server (OpenAI API; see jobs/abci/relabel_nemotron.sh);
needs `openai` + `soundfile` (the nemo-speech venv). Granite runs in-process;
needs torch + transformers (the `granite` env).
"""

from __future__ import annotations

import base64
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from .common import StreamAudio, load_segments, read_jsonl

PROMPTS = {
    # MFA-ready output per the model card's prompt guide: verbatim, fillers,
    # numbers as spoken, no punctuation/capitalization.
    "verbatim": (
        "Transcribe this audio. Include all spoken words and verbal fillers. "
        "Write numbers as spoken. No punctuation or capitalization."
    ),
    # Pilot only: dropped because it deleted the speaker's own speech.
    "nearmic": (
        "Transcribe this audio. Include all spoken words and verbal fillers. "
        "Write numbers as spoken. No punctuation or capitalization. "
        "Transcribe only the speaker nearest to the microphone. Do not transcribe any other voices."
    ),
}
GRANITE_PROMPT = "<|audio|>can you transcribe the speech into a written format?"


def _done(path, variant):
    """Ids already transcribed. Rows carry the audio variant they were made on
    (rows without one predate per-stage audio and are accepted); resuming on
    another variant would mix the two, so it is refused."""
    if not os.path.exists(path):
        return set()
    rows = read_jsonl(path)
    other = {r["audio"] for r in rows if r.get("audio") not in (None, variant)}
    if other:
        raise SystemExit(f"{path} was made on {sorted(other)} audio, relabel.audio.asr is {variant!r}: "
                         "move it away to re-transcribe")
    return {r["id"] for r in rows}


def run_nemotron(run, cfg, variant="raw", log=print) -> dict:
    from openai import OpenAI

    name = cfg.get("prompt", "verbatim")
    path = os.path.join(run, f"hyp_nemotron_{name}.jsonl")
    segs = load_segments(run)
    audio = StreamAudio(run, variant)
    client = OpenAI(base_url=cfg["url"], api_key="EMPTY", timeout=600)

    def transcribe(seg):
        b64 = base64.b64encode(audio.wav_bytes(seg)).decode()
        r = client.chat.completions.create(
            model=cfg["model"],
            messages=[{"role": "user", "content": [
                {"type": "text", "text": PROMPTS[name]},
                {"type": "audio_url", "audio_url": {"url": f"data:audio/wav;base64,{b64}"}},
            ]}],
            temperature=0, max_tokens=1024,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}, "seed": 0},
        )
        return r.choices[0].message.content or ""

    done = _done(path, variant)
    todo = [s for s in segs if s["id"] not in done]
    for s in todo:            # load streams in the main thread (cache is not thread-safe on first load)
        audio.get(s)
    t0, n_audio = time.time(), sum(s["end"] - s["start"] for s in todo)
    n_err = 0
    with open(path, "a") as f, ThreadPoolExecutor(int(cfg.get("workers", 64))) as ex:
        futs = {ex.submit(transcribe, s): s for s in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            s = futs[fut]
            try:
                text, err = fut.result(), None
            except Exception as e:  # noqa: BLE001 - keep going; failures are listed, re-run retries
                text, err = None, repr(e)[:300]
                n_err += 1
            f.write(json.dumps({"id": s["id"], "text": text, "error": err, "audio": variant}) + "\n")
            if i % 200 == 0:
                f.flush()
                log(f"[nemotron:{name}] {i}/{len(todo)}", flush=True)
    dt = time.time() - t0
    log(f"[nemotron:{name}] done {len(todo)} segments, {n_audio/3600:.2f} h audio in {dt:.0f} s "
        f"(RTFx {n_audio/max(dt, 1e-9):.0f}), {n_err} errors", flush=True)
    return {"run": str(run), "segments": len(todo), "errors": n_err}


def run_granite(run, cfg, variant="raw", log=print) -> dict:
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    path = os.path.join(run, "hyp_granite.jsonl")
    segs = load_segments(run)
    done = _done(path, variant)
    todo = sorted((s for s in segs if s["id"] not in done), key=lambda s: s["end"] - s["start"])
    dev = "cuda"
    processor = AutoProcessor.from_pretrained(cfg["model"])
    tok = processor.tokenizer
    model = AutoModelForSpeechSeq2Seq.from_pretrained(cfg["model"], device_map=dev,
                                                      torch_dtype=torch.bfloat16).eval()
    prompt = tok.apply_chat_template([{"role": "user", "content": GRANITE_PROMPT}],
                                     tokenize=False, add_generation_prompt=True)
    audio = StreamAudio(run, variant)
    bs, mnt = int(cfg.get("batch", 16)), int(cfg.get("max_new_tokens", 400))

    @torch.inference_mode()
    def decode(batch):
        wavs = [torch.from_numpy(audio.get(s)) for s in batch]
        inputs = processor([prompt] * len(batch), wavs, device=dev, return_tensors="pt").to(dev)
        gen = model.generate(**inputs, max_new_tokens=mnt, do_sample=False, num_beams=1)
        new = gen[:, inputs["input_ids"].shape[-1]:]
        return tok.batch_decode(new, add_special_tokens=False, skip_special_tokens=True)

    t0, n_audio, n_err = time.time(), sum(s["end"] - s["start"] for s in todo), 0
    with open(path, "a") as f:
        for i in range(0, len(todo), bs):
            batch = todo[i:i + bs]
            try:
                texts = decode(batch)
            except Exception as e:  # noqa: BLE001
                log(f"batch failed ({e!r:.200}); retrying one by one", flush=True)
                texts = []
                for s in batch:
                    try:
                        texts.append(decode([s])[0])
                    except Exception as e1:  # noqa: BLE001
                        texts.append(None)
                        n_err += 1
                        log(f"  {s['id']} failed: {e1!r:.200}", flush=True)
            for s, t in zip(batch, texts):
                f.write(json.dumps({"id": s["id"], "text": t, "audio": variant}) + "\n")
            f.flush()
            if (i // bs) % 20 == 0:
                log(f"[granite] {i + len(batch)}/{len(todo)}", flush=True)
    dt = time.time() - t0
    log(f"[granite] done {len(todo)} segments, {n_audio/3600:.2f} h audio in {dt:.0f} s "
        f"(RTFx {n_audio/max(dt, 1e-9):.0f}), {n_err} errors", flush=True)
    return {"run": str(run), "segments": len(todo), "errors": n_err}
