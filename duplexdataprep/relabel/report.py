"""Across shards: run summary, stream-level DNSMOS filter, and the readers export uses.

Rows from the standalone openyap-relabel runs (keyed conv/spk) are read too:
`source.legacy_stream(conv, spk)` maps them to this package's stream ids.
"""

from __future__ import annotations

import collections
import json

from ..core.dnsmos import read_scores
from .config import shard_dirs


def row_stream(source, r) -> str:
    return r.get("stream") or source.legacy_stream(r["conv"], r["spk"])


def iter_final(cfg, final_dir="final"):
    for _, r in iter_final_runs(cfg, final_dir):
        yield r


def iter_final_runs(cfg, final_dir="final"):
    """(shard dir, final row) over every finished shard."""
    for d in shard_dirs(cfg):
        p = d / final_dir / "segments.jsonl"
        if p.exists():
            with open(p) as fh:
                for ln in fh:
                    yield d, json.loads(ln)


def stream_scores(source, cfg) -> dict[str, dict]:
    """{stream: {sig, bak, ovr}} from the DNSMOS CSV (None where unscored)."""
    f = lambda v: float(v) if v not in ("", "None", None) else None  # noqa: E731
    out = {}
    for key, r in read_scores(cfg["dnsmos_csv"]).items():
        stream = source.legacy_stream(*key.split("|")) if "|" in key else key
        out[stream] = {"sig": f(r["sig_median"]), "bak": f(r["bak_median"]), "ovr": f(r["ovr_median"])}
    return out


def summary(source, cfg, final_dir="final", log=print) -> dict:
    seg, dur, words, single = (collections.Counter() for _ in range(4))
    done, missing = [], []
    for d in shard_dirs(cfg):
        if not (d / final_dir / "summary.md").exists():
            missing.append(d.name)
            continue
        done.append(d.name)
        for ln in open(d / final_dir / "segments.jsonl"):
            r = json.loads(ln)
            k = r["final"]
            seg[k] += 1
            dur[k] += r["end"] - r["start"]
            words[k] += r["n_words"]
            single[k] += r["single_word"]
    T = sum(dur.values()) or 1.0
    L = [f"# {source.name}: final labels", "",
         f"shards finished: {len(done)}/{cfg['n_shards']}" + (f" (missing: {', '.join(missing)})" if missing else ""),
         f"timing flag: median |reference - MFA| start > {cfg['finalize']['max_drift_ms']:.0f} ms (no offset correction)", "",
         "| final status | segments | hours | % audio | of which single-word |", "|---|---|---|---|---|"]
    for k, n in seg.most_common():
        L.append(f"| {k} | {n} | {dur[k] / 3600:.1f} | {100 * dur[k] / T:.1f} | {single[k]} |")
    L += ["", f"ok: {seg['ok']} segments, {words['ok']} aligned words, {dur['ok'] / 3600:.1f} h of "
          f"{T / 3600:.1f} h segment audio",
          f"per shard: shard_XX/{final_dir}/{{segments.jsonl, textgrids/, summary.md}}"]
    (cfg["out"] / "summary.md").write_text("\n".join(L) + "\n")
    log("\n".join(L), flush=True)
    return {"done": done, "missing": missing, "ok_hours": round(dur["ok"] / 3600, 2)}


def dnsmos_filter(source, cfg, report_thresholds=(2.5, 2.75, 3.0), final_dir="final", log=print) -> dict:
    """Keep whole streams whose speech-only DNSMOS OVRL >= relabel.min_ovr.

    Writes <out>/dnsmos_filter.tsv (stream, session, sig, bak, ovr, keep) and
    dnsmos_filter.md. Labels are not copied: export joins on the stream."""
    min_ovr = float(cfg["min_ovr"])
    hours = collections.defaultdict(collections.Counter)
    session = {}
    for r in iter_final(cfg, final_dir):
        k = row_stream(source, r)
        hours[k][r["final"]] += (r["end"] - r["start"]) / 3600
        session[k] = r.get("session") or r.get("conv")
    mos = stream_scores(source, cfg)
    keep = lambda v, t: v is not None and v >= t  # noqa: E731
    rows = [(k, session[k], mos.get(k, {}).get("sig"), mos.get(k, {}).get("bak"),
             mos.get(k, {}).get("ovr")) for k in sorted(hours)]
    with open(cfg["out"] / "dnsmos_filter.tsv", "w") as f:
        f.write(f"stream\tsession\tdnsmos_sig\tdnsmos_bak\tdnsmos_ovr\tkeep_ovr_ge_{min_ovr}\n")
        for k, sess, sig, bak, ovr in rows:
            f.write(f"{k}\t{sess}\t{sig}\t{bak}\t{ovr}\t{int(keep(ovr, min_ovr))}\n")
    tot_ok = sum(h["ok"] for h in hours.values()) or 1e-9
    tot = sum(sum(h.values()) for h in hours.values())
    no_mos = sum(1 for r in rows if r[4] is None)
    L = [f"# {source.name}: stream-level DNSMOS filter", "",
         f"Streams: {len(rows)} ({no_mos} without a speech-only DNSMOS score, always dropped). "
         f"Labelled audio: {tot:.1f} h, of which ok {tot_ok:.1f} h.",
         f"Applied threshold (keep column in dnsmos_filter.tsv): OVRL >= {min_ovr}.", "",
         "| keep if OVRL >= | streams kept | % streams | ok hours kept | % of ok hours |",
         "|---|---|---|---|---|"]
    for t in report_thresholds:
        ks = [r for r in rows if keep(r[4], t)]
        ok = sum(hours[r[0]]["ok"] for r in ks)
        L.append(f"| {t} | {len(ks)} | {len(ks) / max(len(rows), 1):.1%} | {ok:.1f} | {ok / tot_ok:.1%} |")
    (cfg["out"] / "dnsmos_filter.md").write_text("\n".join(L) + "\n")
    log("\n".join(L), flush=True)
    return {"streams": len(rows), "kept": sum(keep(r[4], min_ovr) for r in rows), "no_score": no_mos,
            "tsv": str(cfg["out"] / "dnsmos_filter.tsv")}


__all__ = ["dnsmos_filter", "iter_final", "iter_final_runs", "row_stream", "stream_scores", "summary"]
