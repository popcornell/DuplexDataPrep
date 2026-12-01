"""Stage 6: final pseudo-labels of a shard -- MFA word/phone timings plus per-segment flags.

Per segment:
  text_status  from the agreement filter (trusted / flag_* / empty)
  drift_ms     median |reference start - MFA start| over paired words; only
               for streams with real reference word times (None otherwise)
  final        "ok" if text_status == trusted and drift_ms <= max_drift_ms,
               else the first failing reason: the text flag, "flag_unaligned"
               or "flag_timing"
No offset correction (the ~45 ms reference-vs-MFA offset was judged acceptable).

With relabel.stages.mfa false there is no alignment: final = "ok" for trusted
text, words and phones stay empty, drift_ms is None.

Writes final/segments.jsonl (words as [start, end, word], stream time),
final/textgrids/<stream>.TextGrid (tiers words, phones, segments = final status)
and final/summary.md. Needs praatio + soundfile (mfa env).
"""

from __future__ import annotations

import collections
import difflib
import json
import re
import statistics as st

from .common import load_streams, read_jsonl, wav16k

norm = lambda w: re.sub(r"[^a-z']", "", w.lower())  # noqa: E731
SKIP = {"", "<eps>", "sil", "spn"}


def finalize_shard(run, cfg, final_dir="final", variant="raw", use_mfa=True, log=print) -> dict:
    """`variant`: any 16 kHz copy of the shard (only its duration is read)."""
    import soundfile as sf
    from praatio import textgrid

    max_drift = float(cfg["max_drift_ms"])
    m = run / "mfa"
    fin = run / final_dir
    (fin / "textgrids").mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(run / "filtered.jsonl")
    streams = load_streams(run)
    pieces = collections.defaultdict(list)
    if use_mfa:
        for p in read_jsonl(m / "split_map_stream.jsonl"):
            pieces[p["seg"]].append(p)

    aligned = {}

    def stream_items(stream):
        if stream not in aligned:
            path = m / "aligned_stream" / f"{stream}.TextGrid"
            if not path.exists():
                aligned[stream] = None
            else:
                tg = textgrid.openTextgrid(str(path), includeEmptyIntervals=False)
                wt = next(n for n in tg.tierNames if n.endswith("words"))
                pt = next(n for n in tg.tierNames if n.endswith("phones"))
                grab = lambda t: [(round(e.start, 3), round(e.end, 3), e.label)  # noqa: E731
                                  for e in tg.getTier(t).entries if e.label not in SKIP]
                aligned[stream] = (grab(wt), grab(pt))
        return aligned[stream]

    def piece_items(p):
        c = stream_items(p["stream"])
        if c is None:
            return None, None
        inside = lambda iv: [x for x in iv if p["start"] <= (x[0] + x[1]) / 2 < p["end"]]  # noqa: E731
        w = inside(c[0])
        return (w, inside(c[1])) if w else (None, None)

    ref = {k: [(w[0], norm(w[2])) for w in s["words"]] for k, s in streams.items() if s["timed"]}
    out_rows = []
    per_stream = collections.defaultdict(lambda: {"words": [], "phones": [], "segs": []})
    for r in rows:
        words, phones, ok = [], [], bool(pieces.get(r["id"]))
        for p in sorted(pieces.get(r["id"], []), key=lambda p: p["start"]):
            w, ph = piece_items(p)
            if w is None:
                ok = False
                break
            words += w
            phones += ph
        drift = None
        if ok and words and r["stream"] in ref:
            pw = [w for w in ref[r["stream"]] if r["start"] - 0.5 <= w[0] < r["end"] + 0.5]
            sm = difflib.SequenceMatcher(a=[norm(w[2]) for w in words], b=[w[1] for w in pw], autojunk=False)
            d = [abs(pw[b.b + i][0] - words[b.a + i][0]) for b in sm.get_matching_blocks() for i in range(b.size)]
            drift = round(1000 * st.median(d)) if d else None
        if r["status"] == "empty":
            final = "empty"
        elif r["status"] != "trusted":
            final = r["status"]
        elif not use_mfa:
            final = "ok"
        elif not ok or not words:
            final = "flag_unaligned"
        elif drift is not None and drift > max_drift:
            final = "flag_timing"
        else:
            final = "ok"
        out_rows.append({"id": r["id"], "stream": r["stream"], "session": r["session"],
                         "start": r["start"], "end": r["end"], "final": final,
                         "text_status": r["status"], "drift_ms": drift, "n_words": len(words),
                         "single_word": len(words) == 1, "text": r["text"], "words": words})
        s = per_stream[r["stream"]]
        s["words"] += words
        s["phones"] += phones
        s["segs"].append((r["start"], r["end"], final))
    with open(fin / "segments.jsonl", "w") as f:
        for x in out_rows:
            f.write(json.dumps(x) + "\n")

    for stream, s in per_stream.items():
        dur = sf.info(str(wav16k(run, stream, variant))).duration

        def clean(iv):  # sorted, non-overlapping, inside [0, dur]
            out, last = [], 0.0
            for b, e, lab in sorted(iv):
                b, e = max(b, last), min(e, dur)
                if e - b > 0.001:
                    out.append((b, e, lab))
                    last = e
            return out

        tg = textgrid.Textgrid()
        tg.addTier(textgrid.IntervalTier("words", clean(s["words"]), 0, dur))
        tg.addTier(textgrid.IntervalTier("phones", clean(s["phones"]), 0, dur))
        tg.addTier(textgrid.IntervalTier("segments", clean(s["segs"]), 0, dur))
        tg.save(str(fin / "textgrids" / f"{stream}.TextGrid"), format="long_textgrid",
                includeBlankSpaces=True)

    T = sum(x["end"] - x["start"] for x in out_rows) or 1.0
    L = [f"# Final labels ({run.name})", "",
         (f"timing flag: median |reference - MFA| start > {max_drift:.0f} ms (no offset correction applied)"
          if use_mfa else "no MFA (relabel.stages.mfa: false): ok = trusted text, no word times"), "",
         "| final status | segments | % audio | of which single-word |", "|---|---|---|---|"]
    for k, n in collections.Counter(x["final"] for x in out_rows).most_common():
        xs = [x for x in out_rows if x["final"] == k]
        L.append(f"| {k} | {n} | {100 * sum(x['end'] - x['start'] for x in xs) / T:.1f} | "
                 f"{sum(x['single_word'] for x in xs)} |")
    ok = [x for x in out_rows if x["final"] == "ok"]
    L += ["", f"ok: {len(ok)} segments, {sum(x['n_words'] for x in ok)} aligned words, "
          f"{sum(x['end'] - x['start'] for x in ok) / 3600:.2f} h of {T / 3600:.2f} h segment audio",
          f"per-stream TextGrids: {len(per_stream)} in {final_dir}/textgrids (tiers: words, phones, segments)"]
    (fin / "summary.md").write_text("\n".join(L) + "\n")
    log("\n".join(L), flush=True)
    return {"run": str(run), "segments": len(out_rows), "ok": len(ok)}
