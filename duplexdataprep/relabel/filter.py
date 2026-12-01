"""Stage 4: agreement filter -- is the Nemotron transcript of a segment trusted for MFA?

Text for MFA = cleaned Nemotron verbatim (`text.clean_nemo`). Votes, each a
loose WER against Nemotron:
  - Granite (unless relabel.stages.granite is false)
  - the reference labels, unless this stream's reference words also occur in
    a partner stream of the same session (share > dup_thr): those labels
    picked up the partner and get no vote
trusted = at least one vote <= thr. Otherwise the first matching flag:
flag_nemo_empty / empty, flag_multispk (<spk:N> tag), flag_pii, flag_no_vote
(no vote and > 2 words), flag_disagree.

Writes filtered.jsonl and filter.md in the shard directory.
"""

from __future__ import annotations

import collections

from .common import load_segments, load_streams, read_jsonl, write_jsonl
from .text import clean_nemo, loose, lwer


def _tok(w):
    return w.lower().strip(".,?!\"'")


def provided_dup(stream, partners):
    """Share of this stream's reference words (>= 3 letters) that also occur in
    a partner's reference within 1 s."""
    idx = collections.defaultdict(list)
    for p in partners:
        for s, _, w in p["words"]:
            idx[_tok(w)].append(s)
    cand = [(s, _tok(w)) for s, _, w in stream["words"] if len(_tok(w)) >= 3]
    hit = sum(1 for t, w in cand if any(abs(t - u) < 1.0 for u in idx.get(w, [])))
    return hit / max(len(cand), 1)


def filter_shard(run, cfg, nemotron_prompt="verbatim", use_granite=True, log=print) -> dict:
    thr, dup_thr = float(cfg["thr"]), float(cfg["dup_thr"])
    segs = load_segments(run)
    streams = load_streams(run)
    by_sess = collections.defaultdict(list)
    for st in streams.values():
        by_sess[st["session"]].append(st)
    dup = {k: (provided_dup(st, [p for p in by_sess[st["session"]] if p["stream"] != k])
               if st["timed"] else 0.0)
           for k, st in streams.items()}
    hyp = {name: {r["id"]: r.get("text") or "" for r in read_jsonl(run / f"hyp_{name}.jsonl")}
           for name in [f"nemotron_{nemotron_prompt}"] + (["granite"] if use_granite else [])}

    rows = []
    for s in segs:
        nemo_raw = hyp[f"nemotron_{nemotron_prompt}"].get(s["id"], "")
        text, multi = clean_nemo(nemo_raw)
        gr, pv = hyp.get("granite", {}).get(s["id"], ""), s.get("provided_text") or ""
        prov_ok = dup[s["stream"]] <= dup_thr
        w_g = lwer(nemo_raw, gr) if use_granite else None
        w_p = lwer(nemo_raw, pv) if prov_ok else None
        votes = [w for w in (w_g, w_p) if w is not None]
        n_other = max(len(loose(gr).split()), len(loose(pv).split()))
        if not text.split():
            status = "flag_nemo_empty" if n_other >= 3 else "empty"
        elif multi:
            status = "flag_multispk"
        elif s.get("has_pii_tag"):
            status = "flag_pii"
        elif not votes:
            status = "trusted" if len(text.split()) <= 2 else "flag_no_vote"
        elif min(votes) <= thr:
            status = "trusted"
        else:
            status = "flag_disagree"
        rows.append({"id": s["id"], "stream": s["stream"], "session": s["session"],
                     "start": s["start"], "end": s["end"], "status": status, "text": text,
                     "lwer_granite": w_g, "lwer_provided": w_p, "provided_ok": prov_ok})
    write_jsonl(run / "filtered.jsonl", rows)

    dur = lambda r: r["end"] - r["start"]  # noqa: E731
    T = sum(map(dur, rows)) or 1.0
    L = [f"# Agreement filter ({run.name})", "",
         f"threshold: loose WER <= {thr} vs {'Granite or ' if use_granite else ''}reference labels "
         f"(reference skipped where dup > {dup_thr})", "",
         "| status | segments | % audio |", "|---|---|---|"]
    for st, n in collections.Counter(r["status"] for r in rows).most_common():
        L.append(f"| {st} | {n} | {100 * sum(dur(r) for r in rows if r['status'] == st) / T:.1f} |")
    bad = sorted(k for k, v in dup.items() if v > dup_thr)
    L += ["", f"streams whose reference labels contain partner words: {bad or 'none'}"]
    (run / "filter.md").write_text("\n".join(L) + "\n")
    log("\n".join(L), flush=True)
    return {"run": str(run), "segments": len(rows),
            "statuses": dict(collections.Counter(r["status"] for r in rows))}

