"""DNSMOS P.835 per speaker channel, on that channel's speech only.

Ported from openyap-relabel's `dnsmos.py` (protocol decided 2026-11-08); it
replaces the earlier 12 x 10 s speech-dense-window protocol.

Model: microsoft/DNS-Challenge `DNSMOS/sig_bak_ovr.onnx` (regular, not
personalized) with the polyfit of `dnsmos_local.py`; its window scores
reproduce OpenYAP's shipped values (corr >= 0.999).

Speech regions: the channel's reference words (`Channel.words`; its turns when
it has none) merged across gaps < `merge_gap` (0.5 s); regions shorter than
`min_region` (2.0 s: backchannels, single words) are dropped. The kept regions
are concatenated, scored with 9.01 s windows every 3 s, and the channel's score
is the median over windows. A channel with less than 9.01 s of kept speech gets
no score (empty), and the stream filter drops it.

Any audio rate is resampled to 16 kHz. Two files are written, whatever the
corpus size (the group has a file-count quota): `<out_csv>` (one row per
channel) and `<out_csv>.details.jsonl.gz` (regions + window scores). Re-running
with the same `out_csv` only scores channels missing from it.

CPU only: needs numpy, scipy, soundfile, onnxruntime.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import os
from multiprocessing import Pool
from pathlib import Path

from .sharding import shard_of

SR, WIN, STEP = 16000, 9.01, 3.0
FIELDS = ["stream", "session", "speaker", "duration_s", "regions", "speech_s", "windows",
          "sig_median", "bak_median", "ovr_median", "audio"]
_S = None
_POLY = None


def _init(model):
    global _S, _POLY
    import numpy as np
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = o.inter_op_num_threads = 1
    _S = ort.InferenceSession(model, o, providers=["CPUExecutionProvider"])
    _POLY = (np.poly1d([-0.08397278, 1.22083953, 0.0052439]),
             np.poly1d([-0.13166888, 1.60915514, -0.39604546]),
             np.poly1d([-0.06766283, 1.11546468, 0.04602535]))


def speech_regions(spans, merge_gap, min_region):
    regs = []
    for s, e in sorted((s, e) for s, e in spans if e > s):
        if regs and s - regs[-1][1] < merge_gap:
            regs[-1][1] = max(regs[-1][1], e)
        else:
            regs.append([s, e])
    return [(s, e) for s, e in regs if e - s >= min_region]


def _score_windows(x):
    L, H = int(WIN * SR), int(STEP * SR)
    out = []
    for st in range(0, len(x) - L + 1, H):
        s, b, o = _S.run(None, {"input_1": x[None, st:st + L]})[0][0]
        out.append((float(_POLY[0](s)), float(_POLY[1](b)), float(_POLY[2](o))))
    return out


def _stream(job):
    import numpy as np
    import soundfile as sf

    meta, path, regs = job
    a, sr = sf.read(path, dtype="float32")
    if a.ndim > 1:
        a = a.mean(1)
    if sr != SR:
        from scipy.signal import resample_poly
        g = math.gcd(sr, SR)
        a = resample_poly(a, SR // g, sr // g).astype(np.float32)
    x = (np.concatenate([a[int(s * SR):int(e * SR)] for s, e in regs])
         if regs else np.zeros(0, np.float32))
    w = _score_windows(x) if len(x) >= int(WIN * SR) else []
    med = lambda i: round(float(np.median([v[i] for v in w])), 3) if w else None  # noqa: E731
    row = {**meta, "duration_s": round(len(a) / SR, 1), "regions": len(regs),
           "speech_s": round(len(x) / SR, 1), "windows": len(w),
           "sig_median": med(0), "bak_median": med(1), "ovr_median": med(2), "audio": path}
    return {"row": row, "regions": [(round(s, 2), round(e, 2)) for s, e in regs],
            "windows": [[round(v, 2) for v in t] for t in w]}


def read_scores(path) -> dict[str, dict]:
    """CSV -> {stream: row}. Also reads the standalone openyap-relabel CSVs,
    whose rows are keyed (conv, spk) -- those come back keyed `conv|spk`."""
    out = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            key = r.get("stream") or f"{r['conv']}|{r['spk']}"
            out[key] = r
    return out


def score(source, out_csv, audio=None, shard=0, n_shards=1, limit=0, workers=32,
          resume=True, log=print) -> dict:
    cfg = source.config.get("dnsmos") or {}
    model = cfg.get("model")
    if not model or not Path(model).exists():
        raise FileNotFoundError(f"dnsmos.model (sig_bak_ovr.onnx) not found: {model!r}")
    merge_gap = float(cfg.get("merge_gap", 0.5))
    min_region = float(cfg.get("min_region", 2.0))

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    det_path = Path(str(out_csv) + ".details.jsonl.gz")
    rows, details = {}, {}
    if resume and out_csv.exists() and det_path.exists():
        with gzip.open(det_path, "rt") as fh:
            for ln in fh:
                d = json.loads(ln)
                if "stream" in d["row"]:
                    details[d["row"]["stream"]] = d
        rows = {k: d["row"] for k, d in details.items()}

    jobs, missing = [], []
    for ch in source.channels(limit=limit, audio=audio):
        if shard_of(ch.group_index, n_shards) != shard or ch.file_id in rows:
            continue
        if not Path(ch.audio_path).exists():
            missing.append(str(ch.audio_path))
            continue
        spans = [(s, e) for s, e, _ in (ch.words or ch.turns)]
        meta = {"stream": ch.file_id, "session": ch.conversation, "speaker": ch.speaker}
        jobs.append((meta, str(ch.audio_path), speech_regions(spans, merge_gap, min_region)))
    log(f"[dnsmos] {source.name} shard {shard}/{n_shards}: {len(jobs)} channels to score, "
        f"{len(rows)} already scored, {len(missing)} missing audio", flush=True)

    with Pool(workers, initializer=_init, initargs=(model,)) as pool:
        for i, d in enumerate(pool.imap_unordered(_stream, jobs), 1):
            rows[d["row"]["stream"]] = d["row"]
            details[d["row"]["stream"]] = d
            if i % 200 == 0:
                log(f"[dnsmos] {i}/{len(jobs)}", flush=True)
    if not rows:
        raise SystemExit("no channels scored")

    tmp = Path(str(det_path) + ".tmp")
    with gzip.open(tmp, "wt") as fh:
        for k in sorted(details):
            d = dict(details[k])
            d.update(metric="dnsmos_p835 on speech only", merge_gap_s=merge_gap,
                     min_region_s=min_region, window_s=WIN, step_s=STEP)
            fh.write(json.dumps(d) + "\n")
    os.replace(tmp, det_path)
    tmp = Path(str(out_csv) + ".tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows[k] for k in sorted(rows))
    os.replace(tmp, out_csv)

    ov = sorted(r["ovr_median"] for r in rows.values() if r["ovr_median"] is not None)
    stats = {"shard": shard, "scored": len(ov), "new": len(jobs),
             "no_score": len(rows) - len(ov), "missing_audio": len(missing),
             "output": str(out_csv)}
    if ov:
        stats["OVRL"] = {"p10": ov[len(ov) // 10], "median": ov[len(ov) // 2],
                         "p90": ov[9 * len(ov) // 10]}
    return stats
