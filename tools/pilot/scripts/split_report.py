"""Compare whole-segment MFA vs split-at-pauses MFA, both against the provided word timestamps.

Per original segment, MFA words (split pieces shifted back to stream time) are paired with provided
words by sequence alignment; the per-segment median |start difference| is the drift measure.
A segment with median |diff| > 200 ms is counted as an MFA failure.
Note: the split points come from the provided timestamps, so pieces are anchored to them at pauses;
timings inside a piece are still MFA's own.
Runs in the MFA env (praatio). Writes <out>/mfa/split_report.md.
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
SPOT = ["conv_f733f9bc9cc9_b_00082", "conv_f733f9bc9cc9_a_00021", "conv_068fb2704163_b_00115",
        "conv_f733f9bc9cc9_a_00028", "conv_f733f9bc9cc9_b_00047", "conv_068fb2704163_b_00045"]


def tg_words(path, offset):
    if not os.path.exists(path):
        return None
    tg = textgrid.openTextgrid(path, includeEmptyIntervals=False)
    return [(offset + e.start, offset + e.end, norm(e.label)) for e in tg.getTier("words").entries if norm(e.label) not in SKIP]


def ll_table(path):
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
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    m = os.path.join(a.out, "mfa")
    rows = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(a.out, "filtered.jsonl"))}
    pieces = collections.defaultdict(list)
    for l in open(os.path.join(m, "split_map.jsonl")):
        p = json.loads(l)
        pieces[p["seg"]].append(p)
    prov = {}
    res = {"whole": {}, "split": {}}
    for sid, r in rows.items():
        if sid not in pieces:
            continue
        sub = f"{r['conv']}_{r['spk']}"
        whole = tg_words(os.path.join(m, "aligned", sub, sid + ".TextGrid"), r["start"])
        split, ok = [], True
        for p in sorted(pieces[sid], key=lambda p: p["start"]):
            w = tg_words(os.path.join(m, "aligned_split", sub, p["piece"] + ".TextGrid"), p["start"])
            if w is None:
                ok = False
                break
            split += w
        key = (r["conv"], r["spk"])
        if key not in prov:
            d = json.load(open(os.path.join(a.data, r["conv"], f"speaker_{r['spk']}_transcript.json")))
            prov[key] = [(w["start"], w["end"], norm(w["word"])) for w in d.get("words", [])]
        pw = [w for w in prov[key] if r["start"] - 0.5 <= w[0] < r["end"] + 0.5]
        for name, mw in (("whole", whole), ("split", split if ok else None)):
            if not mw or not pw:
                continue
            sm = difflib.SequenceMatcher(a=[w[2] for w in mw], b=[w[2] for w in pw], autojunk=False)
            diffs = [pw[b.b + i][0] - mw[b.a + i][0] for b in sm.get_matching_blocks() for i in range(b.size)]
            if diffs:
                res[name][sid] = {"diffs": diffs, "dur": r["end"] - r["start"], "status": r["status"],
                                  "med_abs": st.median(abs(x) for x in diffs)}
    common = sorted(set(res["whole"]) & set(res["split"]))
    T = sum(res["whole"][s]["dur"] for s in common)

    def summary(name, ids):
        R = res[name]
        allv = [x for s in ids for x in R[s]["diffs"]]
        absv = [abs(x) for x in allv]
        fail = [s for s in ids if R[s]["med_abs"] > 0.2]
        return (f"| {name} | {st.median(allv) * 1000:+.0f} | {st.median(absv) * 1000:.0f} | "
                f"{100 * sum(x <= 0.05 for x in absv) / len(absv):.0f} | {100 * sum(x <= 0.1 for x in absv) / len(absv):.0f} | "
                f"{100 * sum(x > 0.5 for x in absv) / len(absv):.1f} | {len(fail)} | {100 * sum(R[s]['dur'] for s in fail) / T:.1f} |")

    L = ["# Whole-segment vs split-at-pauses MFA, measured against the provided timestamps", "",
         f"segments compared: {len(common)} (all filter statuses); words paired with provided words by sequence alignment", "",
         "| alignment | median (provided − MFA) start ms | median abs ms | <= 50 ms % | <= 100 ms % | > 500 ms % "
         "| segments with median abs > 200 ms | their % of audio |",
         "|---|---|---|---|---|---|---|---|"]
    L += [summary("whole", common), summary("split", common)]
    tr = [s for s in common if res["whole"][s]["status"] == "trusted"]
    L += ["", f"Trusted segments only ({len(tr)}):", "",
          "| alignment | median (provided − MFA) start ms | median abs ms | <= 50 ms % | <= 100 ms % | > 500 ms % "
          "| segments with median abs > 200 ms | their % of audio |",
          "|---|---|---|---|---|---|---|---|", summary("whole", tr), summary("split", tr)]
    fixed = [s for s in common if res["whole"][s]["med_abs"] > 0.2 and res["split"][s]["med_abs"] <= 0.2]
    broke = [s for s in common if res["whole"][s]["med_abs"] <= 0.2 and res["split"][s]["med_abs"] > 0.2]
    L += ["", f"Failures fixed by splitting: {len(fixed)}; new failures caused by splitting: {len(broke)}"]
    still = [s for s in common if res["split"][s]["med_abs"] > 0.2]
    if still:
        L += ["", "Still failing after splitting: " + ", ".join(f"{s} ({res['split'][s]['med_abs'] * 1000:.0f} ms)" for s in still[:30])]
    L += ["", "## Spot-check segments 11-16", "", "| id | whole: median abs ms | split: median abs ms | pieces |", "|---|---|---|---|"]
    for s in SPOT:
        if s in common:
            L.append(f"| {s} | {res['whole'][s]['med_abs'] * 1000:.0f} | {res['split'][s]['med_abs'] * 1000:.0f} | {len(pieces[s])} |")
    lw, ls = ll_table(os.path.join(m, "aligned", "alignment_analysis.csv")), ll_table(os.path.join(m, "aligned_split", "alignment_analysis.csv"))
    if lw and ls:
        L += ["", f"MFA speech log-likelihood median: whole {st.median(lw.values()):.1f}, split pieces {st.median(ls.values()):.1f}"]
    open(os.path.join(m, "split_report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
