"""Stage 1: segment each speaker stream into <= max_seg pieces shared by all ASR systems.

Speech regions = union(Silero VAD regions, spans of reference words). Regions
closer than `merge_gap` are merged into islands; islands are packed greedily
into segments, starting a new segment at gaps > `split_gap` or when the segment
would exceed `max_seg`. Islands longer than `max_seg` are split at reference
word boundaries (hard split as a last resort).

Writes, per shard:
  audio16k_<variant>/<stream>.wav   16 kHz mono copy of each stream, one per
                          audio variant a stage uses (`relabel.audio`); VAD
                          runs on the `segment` variant
  segments.jsonl          {id, stream, session, start, end, provided_text, has_pii_tag}

Needs torch, torchaudio, silero_vad, soundfile (the `granite` env on ABCI).
"""

from __future__ import annotations

import os
import re

from .common import SR, audio16k_dir, load_streams, source_audio, wav16k, write_jsonl

PII_RE = re.compile(r"\[[A-Z_]+_\d+\]")
P = {}          # segmentation parameters, set per process
_VAD = None


def merge(intervals, gap):
    out = []
    for s, e in sorted(intervals):
        if out and s - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def split_long(s, e, word_ends, max_seg):
    """Split [s, e] into <= max_seg pieces, preferring reference word boundaries."""
    pieces = []
    while e - s > max_seg:
        cands = [t for t in word_ends if s + 0.5 * max_seg <= t <= s + max_seg]
        cut = max(cands) if cands else s + max_seg
        pieces.append([s, cut])
        s = cut
    pieces.append([s, e])
    return pieces


def build_segments(vad, words, dur, max_seg=30.0, merge_gap=0.3, split_gap=2.0, pad=0.1):
    """`words`: [(start, end, word)]."""
    islands = merge(list(vad) + [(w[0], w[1]) for w in words], merge_gap)
    word_ends = sorted(w[1] for w in words)
    pieces = [p for s, e in islands for p in split_long(s, e, word_ends, max_seg)]
    segs = []
    for s, e in pieces:
        if segs and s - segs[-1][1] <= split_gap and e - segs[-1][0] <= max_seg:
            segs[-1][1] = e
        else:
            segs.append([s, e])
    return [(max(0.0, s - pad), min(dur, e + pad)) for s, e in segs]


def resample_chunked(x, sr, target, chunk_s=300.0, ctx_s=1.0):
    """Resample in 5-min chunks with 1 s context on each side (bounded memory for long streams)."""
    import numpy as np
    import torch
    import torchaudio
    if sr == target:
        return x.astype(np.float32)
    ratio = target / sr
    step, ctx = int(chunk_s * sr), int(ctx_s * sr)
    out = []
    for s0 in range(0, len(x), step):
        a, b = max(0, s0 - ctx), min(len(x), s0 + step + ctx)
        y = torchaudio.functional.resample(torch.from_numpy(np.ascontiguousarray(x[a:b])), sr, target).numpy()
        lo = int(round((s0 - a) * ratio))
        hi = lo + int(round((min(s0 + step, len(x)) - s0) * ratio))
        out.append(y[lo:hi])
    return np.concatenate(out).astype(np.float32)


def _init_worker(params):
    global _VAD
    import torch
    from silero_vad import load_silero_vad
    torch.set_num_threads(1)
    P.update(params)
    _VAD = load_silero_vad()


def process_stream(job):
    """VAD + segmentation for one stream (runs in a worker process)."""
    import soundfile as sf
    import torch
    from silero_vad import get_speech_timestamps

    run, st, variants, vad_variant = job
    stream = st["stream"]
    for v in variants:
        out = wav16k(run, stream, v)
        if out.exists():
            continue
        a, sr = sf.read(source_audio(st, v), dtype="float32", always_2d=True)
        a16 = resample_chunked(a.mean(1) if a.shape[1] > 1 else a[:, 0], sr, SR)
        tmp = str(out) + ".tmp.wav"
        sf.write(tmp, a16, SR, subtype="PCM_16")
        os.replace(tmp, out)
    a16, _ = sf.read(str(wav16k(run, stream, vad_variant)), dtype="float32")
    dur = len(a16) / SR
    ts = get_speech_timestamps(torch.from_numpy(a16), _VAD, sampling_rate=SR, return_seconds=True)
    vad = [(t["start"], t["end"]) for t in ts]
    words = st["words"]
    segs = build_segments(vad, words, dur, **P)
    rows = []
    for i, (s, e) in enumerate(segs):
        text = " ".join(w[2] for w in words if s <= (w[0] + w[1]) / 2 < e)
        rows.append({"id": f"{stream}_{i:05d}", "stream": stream, "session": st["session"],
                     "start": round(s, 3), "end": round(e, 3),
                     "provided_text": text, "has_pii_tag": bool(PII_RE.search(text))})
    vad_s = sum(e - s for s, e in vad)
    seg_s = sum(e - s for s, e in segs)
    msg = (f"{stream}: {dur/60:.1f} min, VAD speech {vad_s/60:.1f} min, "
           f"{len(segs)} segments covering {seg_s/60:.1f} min, {len(words)} reference words")
    return rows, msg


def segment_shard(run, params, variants=("raw",), vad_variant="raw", workers=1, log=print) -> dict:
    """`variants`: the audio variants to copy at 16 kHz; `vad_variant` (one of
    them) is the one VAD runs on."""
    streams = list(load_streams(run).values())
    variants = sorted(set(variants) | {vad_variant})
    for v in variants:
        audio16k_dir(run, v).mkdir(parents=True, exist_ok=True)
    jobs = [(run, st, variants, vad_variant) for st in streams]
    results = {}
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers, initializer=_init_worker, initargs=(params,)) as pool:
            for (_, st, _, _), (rows, msg) in zip(jobs, pool.imap(process_stream, jobs)):
                results[st["stream"]] = rows
                log(msg, flush=True)
    else:
        _init_worker(params)
        for job in jobs:
            rows, msg = process_stream(job)
            results[job[1]["stream"]] = rows
            log(msg, flush=True)
    n = write_jsonl(run / "segments.jsonl", [r for st in streams for r in results[st["stream"]]])
    log(f"wrote {n} segments", flush=True)
    return {"run": str(run), "streams": len(streams), "segments": n, "variants": variants,
            "vad_variant": vad_variant}
