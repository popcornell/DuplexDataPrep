"""Validate bleed_check.py and inspect streams with almost no partner-only time.

1) Positive control: add the partner's audio to stream X at a known delay and gain
   (relative to the partner's own level) and check that the detector flags it.
2) Label overlap: for every conversation, how much of A's provided word time overlaps B's,
   and how many of A's words also appear in B's transcript at about the same time
   (= one side's labels containing the other speaker's words).
Output: <out>/validate.md
"""
import argparse
import json
import os
import random
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bleed_check import DATA, analyze_arrays, load, verdict  # noqa: E402
from common import read_conv_list, run_dir  # noqa: E402

GAINS_DB = [-10, -20, -30, -40, -50]
DELAY_S = 0.3


def control(conv):
    xa, sr = load(conv, "a")
    xb, _ = load(conv, "b")
    n = min(len(xa), len(xb))
    xa, xb = xa[:n], xb[:n]
    d = int(DELAY_S * sr)
    leak = np.zeros(n, np.float32)
    leak[d:] = xb[: n - d]
    rows = []
    for g in [None] + GAINS_DB:
        x = xa if g is None else xa + leak * (10 ** (g / 20))
        r = analyze_arrays(conv, x, xb, sr, only="a")[0]
        r["inject_db"] = "none" if g is None else g
        r["verdict"] = verdict(r)
        rows.append(r)
    return rows


def words(conv, spk):
    d = json.load(open(os.path.join(DATA, conv, f"speaker_{spk}_transcript.json")))
    return [(w["start"], w["end"], w["word"].lower().strip(".,?!\"'")) for w in d.get("words", [])]


def overlap(conv):
    wa, wb = words(conv, "a"), words(conv, "b")
    T = int(max([e for _, e, _ in wa + wb] + [1]) * 100) + 1
    ma, mb = np.zeros(T, bool), np.zeros(T, bool)
    for s, e, _ in wa:
        ma[int(s * 100): int(e * 100)] = True
    for s, e, _ in wb:
        mb[int(s * 100): int(e * 100)] = True
    both = (ma & mb).sum()

    def dup(x, y):  # share of x's words (len>=3) with the same word in y within 1 s
        idx = {}
        for s, _, w in y:
            idx.setdefault(w, []).append(s)
        c = [w for s, _, w in x if len(w) >= 3]
        hit = sum(1 for s, _, w in x if len(w) >= 3 and any(abs(s - t) < 1.0 for t in idx.get(w, [])))
        return hit / max(len(c), 1)

    return {"conv": conv, "words_a": len(wa), "words_b": len(wb),
            "overlap_of_a": round(both / max(ma.sum(), 1), 2), "overlap_of_b": round(both / max(mb.sum(), 1), 2),
            "dup_a_in_b": round(dup(wa, wb), 2), "dup_b_in_a": round(dup(wb, wa), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="bleed")
    ap.add_argument("--n_control", type=int, default=12)
    a = ap.parse_args()
    out = run_dir(a.run)
    rows = [json.loads(l) for l in open(os.path.join(out, "bleed.jsonl"))]
    convs = sorted({r["conv"] for r in rows})
    ok = sorted({r["conv"] for r in rows if "env_corr" in r and r["spk"] == "a"})
    ctrl = random.Random(1).sample(ok, min(a.n_control, len(ok)))
    with Pool(os.cpu_count()) as pool:
        cres = [r for rs in pool.imap(control, ctrl) for r in rs]
        ores = list(pool.imap(overlap, convs))

    L = ["# Bleed detector validation", "",
         f"## 1) Positive control: partner audio added to stream a at {int(DELAY_S*1000)} ms delay", "",
         "gain is relative to the partner's own recorded level", "",
         "| inject dB | BLEED | weak | none | median env corr | median z | median margin dB | median gcc peak | gcc lag = 300 ms |",
         "|---|---|---|---|---|---|---|---|---|"]
    for g in ["none"] + GAINS_DB:
        rs = [r for r in cres if r["inject_db"] == g and "env_corr" in r]
        med = lambda k: round(float(np.median([r[k] for r in rs if r.get(k) is not None])), 2) if rs else ""  # noqa: E731
        hit = sum(1 for r in rs if r.get("gcc_lag_ms") is not None and abs(r["gcc_lag_ms"] - 300) <= 20)
        L.append(f"| {g} | " + " | ".join(str(sum(r['verdict'] == v for r in rs)) for v in ("BLEED", "weak", "none"))
                 + f" | {med('env_corr')} | {med('env_z')} | {med('margin_db')} | {med('gcc_peak_ratio')} | {hit}/{len(rs)} |")
    na = {r["conv"] for r in rows if r.get("note")}
    L += ["", "## 2) Overlap between the two sides' provided word timings", "",
          "overlap_of_a = share of A's word time during which B also has a word; dup_a_in_b = share of A's words "
          "(>=3 letters) that also appear in B's transcript within 1 s", ""]
    for name, sel in (("streams flagged 'too little partner-only time'", [o for o in ores if o["conv"] in na]),
                      ("all others", [o for o in ores if o["conv"] not in na])):
        L.append(f"**{name}** ({len(sel)} convs): median overlap "
                 f"{np.median([o['overlap_of_a'] for o in sel] + [o['overlap_of_b'] for o in sel]):.2f}, "
                 f"median dup {np.median([o['dup_a_in_b'] for o in sel] + [o['dup_b_in_a'] for o in sel]):.2f}")
        L.append("")
    L += ["| conv | flagged | words a | words b | overlap of a | overlap of b | dup a in b | dup b in a |",
          "|---|---|---|---|---|---|---|---|"]
    for o in sorted(ores, key=lambda o: -max(o["dup_a_in_b"], o["dup_b_in_a"])):
        L.append(f"| {o['conv']} | {'yes' if o['conv'] in na else ''} | {o['words_a']} | {o['words_b']} | "
                 f"{o['overlap_of_a']} | {o['overlap_of_b']} | {o['dup_a_in_b']} | {o['dup_b_in_a']} |")
    open(os.path.join(out, "validate.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[:40]))


if __name__ == "__main__":
    main()
