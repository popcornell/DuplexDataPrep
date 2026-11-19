"""Measure partner bleed directly from the two streams of each conversation.

For stream X with partner P, look at "partner-only" time: P is talking (provided word timings)
and X is not. If P's voice leaks into X, then during that time:
  1. X's energy envelope follows P's envelope at some fixed lag (network + playback delay),
     well above a null baseline (the same correlation at a large time shift);
  2. X is louder than during mutual silence (margin_db > 0);
  3. GCC-PHAT finds a sharp waveform-level peak at that lag (linear leakage, e.g. loudspeaker
     not fully cancelled). Nonlinear echo-cancellation residue may only show in (1).

Output: <out>/bleed.jsonl (one row per stream) and <out>/bleed.md (summary table).
Reads the original FLACs; no resampling needed (envelopes use 10 ms frames at the native rate).
"""
import argparse
import json
import os
import random
import sys
from multiprocessing import Pool

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, read_conv_list, run_dir, write_jsonl  # noqa: E402

FR = 100            # envelope frames per second (10 ms)
MAX_LAG_S = 3.0     # search window for the bleed delay
PAD_S = 0.3         # padding around provided words when building speaking masks
NULL_SHIFTS_S = [37, 53, 71, 97, 131, -41, -59, -83, -107, -149]


def load(conv, spk):
    a, sr = sf.read(os.path.join(DATA, conv, f"speaker_{spk}.flac"), dtype="float32", always_2d=True)
    return a[:, 0], sr


def envelope(x, sr):
    hop = sr // FR
    n = len(x) // hop
    e = (x[: n * hop].reshape(n, hop) ** 2).mean(1)
    return 10 * np.log10(e + 1e-10)


def speaking_mask(conv, spk, n):
    d = json.load(open(os.path.join(DATA, conv, f"speaker_{spk}_transcript.json")))
    m = np.zeros(n, bool)
    for w in d.get("words", []):
        s, e = int((w["start"] - PAD_S) * FR), int((w["end"] + PAD_S) * FR) + 1
        m[max(s, 0): max(min(e, n), 0)] = True
    return m


def masked_corr(x, y, mask, lag):
    """corr(x[t], y[t - lag]) over t where mask[t] (and t - lag valid)."""
    n = len(x)
    t = np.nonzero(mask)[0]
    t = t[(t - lag >= 0) & (t - lag < n)]
    if len(t) < 500:
        return np.nan
    a, b = x[t], y[t - lag]
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else np.nan


def gcc_phat(x, p, sr, frames, lag_hint, n_chunks=60, chunk_s=2.0):
    """Average PHAT cross-spectrum over partner-only chunks; return (lag_ms, peak/median ratio)."""
    L = int(chunk_s * sr)
    pad = int(MAX_LAG_S * sr)
    hop = sr // FR
    # chunk starts at partner-only stretches that are >= chunk_s long
    starts, run = [], 0
    for i, f in enumerate(frames):
        run = run + 1 if f else 0
        if run == int(chunk_s * FR):
            starts.append((i - run + 1) * hop)
            run = 0
    if len(starts) < 5:
        return None, None
    random.Random(0).shuffle(starts)
    nfft = 1 << int(np.ceil(np.log2(L + 2 * pad)))
    acc = np.zeros(nfft // 2 + 1, complex)
    used = 0
    for s in starts[:n_chunks]:
        if s - pad < 0 or s + L + pad > min(len(x), len(p)):
            continue
        xs = x[s - pad: s + L + pad]          # X with margin so the delayed copy fits
        ps = np.zeros(L + 2 * pad, np.float32)
        ps[pad: pad + L] = p[s: s + L] * np.hanning(L).astype(np.float32)
        X, P = np.fft.rfft(xs, nfft), np.fft.rfft(ps, nfft)
        c = X * np.conj(P)
        acc += c / (np.abs(c) + 1e-12)
        used += 1
    if used < 5:
        return None, None
    cc = np.fft.irfft(acc, nfft)
    lags = np.r_[np.arange(0, pad + 1), np.arange(-pad, 0)]
    vals = np.r_[cc[: pad + 1], cc[-pad:]]
    vals[np.abs(lags) > pad - int(0.05 * sr)] = -np.inf   # ignore lags at the window edge
    k = int(np.argmax(vals))
    vals = np.where(np.isfinite(vals), vals, 0)
    ratio = float(vals[k] / (np.median(np.abs(vals)) + 1e-12))
    return round(1000 * lags[k] / sr, 1), round(ratio, 1)


def analyze(conv):
    try:
        xa, sr = load(conv, "a")
        xb, _ = load(conv, "b")
    except Exception as e:  # noqa: BLE001
        return [{"conv": conv, "error": repr(e)}]
    return analyze_arrays(conv, xa, xb, sr)


def analyze_arrays(conv, xa, xb, sr, only=None):
    n = min(len(xa), len(xb)) // (sr // FR)
    env = {"a": envelope(xa, sr)[:n], "b": envelope(xb, sr)[:n]}
    spk = {s: speaking_mask(conv, s, n) for s in "ab"}
    wav = {"a": xa, "b": xb}
    rows = []
    for me, other in (("a", "b"), ("b", "a")):
        if only and me != only:
            continue
        x, p = env[me], env[other]
        po = spk[other] & ~spk[me]                 # partner-only frames
        sil = ~spk[other] & ~spk[me]               # mutual silence
        own = spk[me] & ~spk[other]
        meta = json.load(open(os.path.join(DATA, conv, f"speaker_{me}_meta.json")))
        r = {"conv": conv, "spk": me, "partner_only_min": round(po.sum() / FR / 60, 1),
             "silent_while_partner_spoke_pct": meta.get("audio_metrics", {}).get("silent_while_partner_spoke_pct")}
        if po.sum() < 30 * FR:
            r["note"] = "too little partner-only time"
            rows.append(r)
            continue
        # 1) envelope correlation vs lag (coarse 20 ms grid, then refine)
        lags = range(-int(MAX_LAG_S * FR), int(MAX_LAG_S * FR) + 1, 2)
        cs = np.array([masked_corr(x, p, po, L) for L in lags])
        k = int(np.nanargmax(cs))
        best = list(lags)[k]
        fine = {L: masked_corr(x, p, po, L) for L in range(best - 2, best + 3)}
        best = max(fine, key=lambda L: -1 if np.isnan(fine[L]) else fine[L])
        null = np.array([masked_corr(x, p, po, int(s * FR)) for s in NULL_SHIFTS_S])
        null = null[~np.isnan(null)]
        r["env_lag_ms"] = best * 10
        r["env_corr"] = round(fine[best], 3)
        r["env_null_mean"] = round(float(null.mean()), 3)
        r["env_z"] = round(float((fine[best] - null.mean()) / (null.std() + 1e-6)), 1)
        # 2) levels
        r["margin_db"] = round(float(np.median(x[po]) - np.median(x[sil])), 1) if sil.sum() > 10 * FR else None
        r["partner_only_vs_own_db"] = round(float(np.median(x[po]) - np.median(x[own])), 1) if own.sum() > 10 * FR else None
        # 3) waveform-level
        r["gcc_lag_ms"], r["gcc_peak_ratio"] = gcc_phat(wav[me], wav[other], sr, po, best)
        # time-resolved: share of 30 s windows with clear envelope tracking at the best lag
        W = 30 * FR
        wins = [masked_corr(x, p, po & (np.arange(n) // W == w), best) for w in range(n // W)]
        wins = [c for c in wins if not np.isnan(c)]
        r["win_share_corr_gt_0.5"] = round(float(np.mean(np.array(wins) > 0.5)), 2) if wins else None
        rows.append(r)
    return rows


def verdict(r):
    if "env_corr" not in r:
        return "n/a"
    strong = r["env_z"] >= 8 and r["env_corr"] >= 0.4 and (r["margin_db"] or 0) >= 3
    weak = r["env_z"] >= 4 and r["env_corr"] >= 0.2
    return "BLEED" if strong else ("weak" if weak else "none")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--convs", help="file with conversation ids (first column)")
    ap.add_argument("--random", type=int, default=0, help="add N random conversations")
    ap.add_argument("--run", default="bleed")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    convs = read_conv_list(a.convs) if a.convs else []
    if a.random:
        allc = sorted(c for c in os.listdir(DATA) if c.startswith("conv_") and c not in convs)
        convs += random.Random(0).sample(allc, a.random)
    with Pool(min(a.workers, len(convs))) as pool:
        rows = [r for rs in pool.imap(analyze, convs) for r in rs]
    for r in rows:
        r["verdict"] = verdict(r)
    out = run_dir(a.run)
    write_jsonl(os.path.join(out, "bleed.jsonl"), rows)

    ok = [r for r in rows if "env_corr" in r]
    lines = ["# Bleed check", "",
             f"streams: {len(rows)} ({len(ok)} analyzable) from {len(convs)} conversations", "",
             "verdict: BLEED = env_z>=8 & env_corr>=0.4 & margin>=3 dB; weak = env_z>=4 & env_corr>=0.2", ""]
    for v in ("BLEED", "weak", "none", "n/a"):
        lines.append(f"- {v}: {sum(r['verdict'] == v for r in rows)}")
    lines += ["", "| conv | spk | silent_pct | partner-only min | env lag ms | env corr | null | z | margin dB | vs own dB | gcc lag ms | gcc peak | win>0.5 | verdict |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        g = lambda k: "" if r.get(k) is None else r.get(k)  # noqa: E731
        lines.append("| " + " | ".join(str(g(k)) for k in (
            "conv", "spk", "silent_while_partner_spoke_pct", "partner_only_min", "env_lag_ms", "env_corr",
            "env_null_mean", "env_z", "margin_db", "partner_only_vs_own_db", "gcc_lag_ms", "gcc_peak_ratio",
            "win_share_corr_gt_0.5", "verdict")) + " |")
    open(os.path.join(out, "bleed.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()
