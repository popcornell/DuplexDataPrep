"""CANDOR tar -> duplex layout (port of openyap-relabel's prepare_candor.py).

Reads straight from `Candor.tar` (`tar:` in the config); only the mp3 and two
JSON members per conversation are read, so the 973 GB tar is never extracted.

    processed/<id>.mp3                     48 kHz stereo, one participant per channel
    processed/channel_map.json             {"L": user_id, "R": user_id}
    transcription/transcribe_output.json   AWS Transcribe, channel identification (ch_0 = L)

Out (`layout_root:`): <id>/speaker_{a,b}.flac (16 kHz mono, L -> a -> channel 0),
speaker_{a,b}_transcript.json, meta.json (written last = done marker).
Decoding uses libsndfile + resample_poly: ffmpeg on ABCI compute nodes is
missing libvmaf.
"""

from __future__ import annotations

import io
import json
import math
import os
import tarfile
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

PREFIX = "Candor/candor_data/"
OUT_SR = 16000


def index(tar_path):
    """{conv: {kind: (offset_data, size)}} for the members we need."""
    idx = {}
    with tarfile.open(tar_path) as t:
        for m in t:
            if not m.isfile() or not m.name.startswith(PREFIX):
                continue
            parts = m.name[len(PREFIX):].split("/")
            if len(parts) != 3:
                continue
            conv, sub, fn = parts
            kind = {("processed", f"{conv}.mp3"): "mp3", ("processed", "channel_map.json"): "chmap",
                    ("transcription", "transcribe_output.json"): "aws"}.get((sub, fn))
            if kind:
                idx.setdefault(conv, {})[kind] = (m.offset_data, m.size)
    return idx


def _read(tar_path, off_size):
    off, size = off_size
    with open(tar_path, "rb") as f:
        f.seek(off)
        return f.read(size)


def aws_words(aws):
    """AWS channel items -> {channel_label: [words]}; punctuation joins the previous word."""
    out = {}
    for ch in aws["results"]["channel_labels"]["channels"]:
        ws = []
        for it in ch["items"]:
            c = it["alternatives"][0]["content"]
            if it["type"] == "punctuation":
                if ws:
                    ws[-1]["word"] += c
                continue
            ws.append({"word": c, "start": float(it["start_time"]), "end": float(it["end_time"]),
                       "type": "word", "conf": float(it["alternatives"][0]["confidence"])})
        out[ch["channel_label"]] = ws
    return out


def _convert(job):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    tar_path, out, conv, members, overwrite = job
    d = os.path.join(out, conv)
    done = os.path.join(d, "meta.json")
    if os.path.exists(done) and not overwrite:
        return conv, "cached"
    if set(members) != {"mp3", "chmap", "aws"}:
        return conv, f"missing {sorted({'mp3', 'chmap', 'aws'} - set(members))}"
    os.makedirs(d, exist_ok=True)
    try:
        x, sr = sf.read(io.BytesIO(_read(tar_path, members["mp3"])), dtype="float32", always_2d=True)
    except Exception as e:  # noqa: BLE001 - reported per conversation
        return conv, f"decode: {e}"
    if x.shape[1] != 2:
        return conv, f"expected stereo, got {x.shape[1]} channels"
    g = math.gcd(sr, OUT_SR)
    for ch, side in ((0, "a"), (1, "b")):
        y = resample_poly(x[:, ch], OUT_SR // g, sr // g) if sr != OUT_SR else x[:, ch]
        sf.write(os.path.join(d, f"speaker_{side}.flac"), np.clip(y, -1, 1), OUT_SR, subtype="PCM_16")
    chmap = json.loads(_read(tar_path, members["chmap"]))
    words = aws_words(json.loads(_read(tar_path, members["aws"])))
    for side, lab in (("a", "ch_0"), ("b", "ch_1")):
        with open(os.path.join(d, f"speaker_{side}_transcript.json"), "w") as fh:
            json.dump({"words": words.get(lab, []),
                       "source": "aws-transcribe (CANDOR transcribe_output.json)"}, fh)
    with open(done, "w") as fh:
        json.dump({"conv": conv, "speaker_a": chmap.get("L"), "speaker_b": chmap.get("R"),
                   "channel_map": chmap, "aws_channels": sorted(words)}, fh)
    return conv, "ok"


def extract_from_tar(source, jobs=8, limit=0, overwrite=False, report=None, log=print, **_) -> dict:
    tar_path = source.config["tar"]
    out = source.config["layout_root"]
    idx = index(tar_path)
    convs = sorted(idx)[: limit or None]
    log(f"[candor] indexed {len(idx)} conversations in {tar_path}", flush=True)
    todo = [(tar_path, out, c, idx[c], overwrite) for c in convs]
    counts, bad = Counter(), []
    with Pool(jobs) as pool:
        for i, (conv, st) in enumerate(pool.imap_unordered(_convert, todo), 1):
            counts[st if st in ("ok", "cached") else "failed"] += 1
            if st not in ("ok", "cached"):
                bad.append((conv, st))
                log(f"[candor] {conv}: {st}", flush=True)
            if i % 100 == 0:
                log(f"[candor] extract {i}/{len(todo)}", flush=True)
    stats = {"conversations": len(todo), "counts": dict(counts), "failures": bad[:50],
             "layout_root": out}
    if report:
        Path(report).write_text(json.dumps(stats, indent=2))
    if len(bad) > 0.01 * max(len(todo), 1):
        raise SystemExit(f"too many failures ({len(bad)}/{len(todo)}): {bad[:5]}")
    return stats
