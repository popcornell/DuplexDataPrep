"""Compare two MFA alignments of the same segments (Nemotron text vs provided text).

Words present in both alignments are paired by sequence alignment of their labels (only pairs
within 1 s of each other count, so repeated words are not paired across the segment). Per segment:
  share50  = share of paired words whose start differs by <= 50 ms
  med_ms   = median |start difference| of paired words
  paired   = paired words / words in the shorter alignment
  agree    = share50 >= --min_share and paired >= --min_paired
Also records each alignment's MFA speech log-likelihood and its count of implausibly short words
(< 50 ms, a sign of MFA squeezing words it could not place).
Runs in the MFA env (praatio). Writes <out>/mfa/compare.jsonl and compare.md.
"""
import argparse
import collections
import csv
import difflib
import json
import os
import re
import statistics as st

from praatio import textgrid

norm = lambda w: re.sub(r"[^a-z']", "", w.lower())  # noqa: E731
SKIP = {"", "<eps>", "spn", "sil", "<unk>"}


def words(path):
    if not os.path.exists(path):
        return None
    tg = textgrid.openTextgrid(path, includeEmptyIntervals=False)
    return [(e.start, e.end, norm(e.label)) for e in tg.getTier("words").entries if norm(e.label) not in SKIP]


def analysis(path):
    out = {}
    if os.path.exists(path):
        for r in csv.DictReader(open(path)):
            try:
                out[os.path.splitext(os.path.basename(r["file"]))[0]] = float(r["speech_log_likelihood"])
            except (KeyError, ValueError):
                pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--min_share", type=float, default=0.8)
    ap.add_argument("--min_paired", type=float, default=0.7)
    a = ap.parse_args()
    m = os.path.join(a.out, "mfa")
    rows = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(a.out, "filtered.jsonl"))}
    ll_n, ll_p = analysis(os.path.join(m, "aligned", "alignment_analysis.csv")), analysis(os.path.join(m, "aligned_prov", "alignment_analysis.csv"))
    res = []
    for sid, r in rows.items():
        sub = f"{r['conv']}_{r['spk']}"
        wn = words(os.path.join(m, "aligned", sub, sid + ".TextGrid"))
        wp = words(os.path.join(m, "aligned_prov", sub, sid + ".TextGrid"))
        if wn is None or wp is None:
            continue
        sm = difflib.SequenceMatcher(a=[w[2] for w in wn], b=[w[2] for w in wp], autojunk=False)
        d = [abs(wn[b.a + i][0] - wp[b.b + i][0]) for b in sm.get_matching_blocks() for i in range(b.size)]
        d = [x for x in d if x < 1.0]
        n_min = max(1, min(len(wn), len(wp)))
        share50 = sum(x <= 0.05 for x in d) / len(d) if d else 0.0
        paired = len(d) / n_min
        res.append({"id": sid, "status": r["status"], "dur": r["end"] - r["start"],
                    "words_nemo": len(wn), "words_prov": len(wp), "paired": round(paired, 2),
                    "share50": round(share50, 2), "med_ms": round(1000 * st.median(d)) if d else None,
                    "short_nemo": sum(e - s < 0.05 for s, e, _ in wn), "short_prov": sum(e - s < 0.05 for s, e, _ in wp),
                    "ll_nemo": ll_n.get(sid), "ll_prov": ll_p.get(sid),
                    "agree": share50 >= a.min_share and paired >= a.min_paired})
    with open(os.path.join(m, "compare.jsonl"), "w") as f:
        for x in res:
            f.write(json.dumps(x) + "\n")

    T = sum(x["dur"] for x in res)
    L = ["# Nemotron-text vs provided-text MFA alignments", "",
         f"segments aligned both ways: {len(res)}; agree = share of paired words within 50 ms >= {a.min_share} "
         f"and paired >= {a.min_paired} of the shorter alignment", "",
         "| filter status | segments | agree % (segments) | agree % (audio) | median share50 | median |start diff| ms |",
         "|---|---|---|---|---|---|"]
    by = collections.defaultdict(list)
    for x in res:
        by[x["status"]].append(x)
    for stt, xs in sorted(by.items(), key=lambda kv: -len(kv[1])) + [("ALL", res)]:
        dur = sum(x["dur"] for x in xs)
        L.append(f"| {stt} | {len(xs)} | {100 * sum(x['agree'] for x in xs) / len(xs):.0f} | "
                 f"{100 * sum(x['dur'] for x in xs if x['agree']) / dur:.0f} | {st.median(x['share50'] for x in xs):.2f} | "
                 f"{st.median(x['med_ms'] for x in xs if x['med_ms'] is not None)} |")
    trusted = [x for x in res if x["status"] == "trusted"]
    both = [x for x in trusted if x["agree"]]
    L += ["", f"**Trusted by text filter AND alignments agree:** {len(both)} segments, "
          f"{100 * sum(x['dur'] for x in both) / T:.1f}% of aligned audio", ""]
    ll = [(x["ll_nemo"], x["ll_prov"]) for x in res if x["ll_nemo"] is not None and x["ll_prov"] is not None]
    if ll:
        L.append(f"MFA speech log-likelihood, segments where both exist ({len(ll)}): Nemotron text better in "
                 f"{100 * sum(n > p for n, p in ll) / len(ll):.0f}%, median nemo {st.median(n for n, _ in ll):.1f} vs "
                 f"provided {st.median(p for _, p in ll):.1f}")
    L.append(f"Implausibly short words (< 50 ms): Nemotron-text alignment {sum(x['short_nemo'] for x in res)}, "
             f"provided-text alignment {sum(x['short_prov'] for x in res)}")
    L += ["", "## Segments 11-16 of the spot-check (largest MFA vs provided timing gap)", "",
          "| id | agree | share50 | med ms | paired | short words nemo/prov | LL nemo/prov |", "|---|---|---|---|---|---|---|"]
    spot = ["conv_f733f9bc9cc9_b_00082", "conv_f733f9bc9cc9_a_00021", "conv_068fb2704163_b_00115",
            "conv_f733f9bc9cc9_a_00028", "conv_f733f9bc9cc9_b_00047", "conv_068fb2704163_b_00045"]
    for x in res:
        if x["id"] in spot:
            L.append(f"| {x['id']} | {x['agree']} | {x['share50']} | {x['med_ms']} | {x['paired']} | "
                     f"{x['short_nemo']}/{x['short_prov']} | {x['ll_nemo']}/{x['ll_prov']} |")
    open(os.path.join(m, "compare.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
