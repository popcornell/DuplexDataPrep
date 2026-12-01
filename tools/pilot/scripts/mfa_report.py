"""Summarize the MFA run by filter status, and compare MFA word timings with the provided ones.

Runs in the MFA env (needs praatio). Reads <out>/filtered.jsonl, <out>/mfa/aligned/**.TextGrid,
alignment_analysis.csv. Writes <out>/mfa/report.md.
"""
import argparse
import collections
import csv
import difflib
import glob
import json
import os
import re
import statistics as st

from praatio import textgrid


def norm(w):
    return re.sub(r"[^a-z']", "", w.lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="outputs/<run> directory")
    ap.add_argument("--data", required=True, help="OpenYAP conversations directory")
    a = ap.parse_args()
    rows = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(a.out, "filtered.jsonl"))}
    rows = {k: r for k, r in rows.items() if r["text"].split()}
    al = os.path.join(a.out, "mfa", "aligned")
    tgs = {os.path.basename(p)[:-9]: p for p in glob.glob(os.path.join(al, "*", "*.TextGrid"))}
    ana = {}
    p = os.path.join(al, "alignment_analysis.csv")
    if os.path.exists(p):
        for r in csv.DictReader(open(p)):
            ana[os.path.splitext(os.path.basename(r["file"]))[0]] = r

    prov = {}

    def provided_words(conv, spk):
        if (conv, spk) not in prov:
            d = json.load(open(os.path.join(a.data, conv, f"speaker_{spk}_transcript.json")))
            prov[(conv, spk)] = [(w["start"], w["end"], norm(w["word"])) for w in d.get("words", [])]
        return prov[(conv, spk)]

    by = collections.defaultdict(lambda: {"n": 0, "aligned": 0, "ll": [], "dev": [], "ds": [], "de": [], "matched": 0, "words": 0})
    for sid, r in rows.items():
        b = by[r["status"]]
        b["n"] += 1
        if sid not in tgs:
            continue
        b["aligned"] += 1
        x = ana.get(sid, {})
        for k, key in (("speech_log_likelihood", "ll"), ("phone_duration_deviation", "dev")):
            try:
                b[key].append(float(x[k]))
            except (KeyError, ValueError):
                pass
        tg = textgrid.openTextgrid(tgs[sid], includeEmptyIntervals=False)
        tier = tg.getTier("words")
        mw = [(r["start"] + e.start, r["start"] + e.end, norm(e.label)) for e in tier.entries
              if norm(e.label) and e.label not in ("<eps>", "spn", "sil")]
        pw = [w for w in provided_words(r["conv"], r["spk"]) if r["start"] - 0.5 <= w[0] < r["end"] + 0.5]
        sm = difflib.SequenceMatcher(a=[w[2] for w in mw], b=[w[2] for w in pw], autojunk=False)
        b["words"] += len(mw)
        for blk in sm.get_matching_blocks():
            for i in range(blk.size):
                m, q = mw[blk.a + i], pw[blk.b + i]
                b["ds"].append(abs(m[0] - q[0]))
                b["de"].append(abs(m[1] - q[1]))
                b["matched"] += 1

    def pct(v, t):
        return f"{100 * sum(x <= t for x in v) / len(v):.0f}" if v else ""

    def med(v, f=1.0, nd=1):
        return f"{st.median(v) * f:.{nd}f}" if v else ""

    L = ["# MFA on the pilot", "",
         "MFA text = cleaned Nemotron verbatim. Timing compared with the provided word timestamps "
         "for words that match in both (sequence alignment).", "",
         "| status | segments | aligned % | median speech LL | median phone dur dev | words matched to provided % "
         "| median abs start diff ms | start <= 50 ms % | start <= 100 ms % | median abs end diff ms |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for stt, b in sorted(by.items(), key=lambda kv: -kv[1]["n"]):
        L.append(f"| {stt} | {b['n']} | {100 * b['aligned'] / b['n']:.0f} | {med(b['ll'])} | {med(b['dev'], nd=2)} | "
                 f"{100 * b['matched'] / max(b['words'], 1):.0f} | {med(b['ds'], 1000, 0)} | {pct(b['ds'], .05)} | "
                 f"{pct(b['ds'], .10)} | {med(b['de'], 1000, 0)} |")
    unal = os.path.join(al, "unalignable_files.csv")
    if os.path.exists(unal):
        L += ["", f"unalignable_files.csv: {sum(1 for _ in open(unal)) - 1} rows"]
    open(os.path.join(a.out, "mfa", "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
