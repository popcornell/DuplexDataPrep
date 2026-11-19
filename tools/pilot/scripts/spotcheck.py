"""Build a Praat spot-check set: MFA vs provided word boundaries, side by side.

Picks segments from the pilot (fixed seed): random trusted ones, trusted ones where MFA and the
provided timings disagree most, and some flagged ones. For each, writes
  NN_<id>.wav        (16 kHz segment audio)
  NN_<id>.TextGrid   tiers: mfa_words, mfa_phones, provided_words, nemotron_text, provided_text
plus index.tsv, and packs everything into spotcheck.tar.gz.
Runs in the MFA env (praatio).
"""
import argparse
import difflib
import json
import os
import random
import re
import shutil
import statistics as st
import tarfile

from praatio import textgrid

n = lambda w: re.sub(r"[^a-z']", "", w.lower())  # noqa: E731


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--n_random", type=int, default=10)
    ap.add_argument("--n_worst", type=int, default=6)
    ap.add_argument("--n_flagged", type=int, default=4)
    ap.add_argument("--max_dur", type=float, default=20.0)
    a = ap.parse_args()
    rows = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(a.out, "filtered.jsonl"))}
    segs = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(a.out, "segments.jsonl"))}
    al = os.path.join(a.out, "mfa", "aligned")
    prov = {}

    def provided(conv, spk):
        if (conv, spk) not in prov:
            d = json.load(open(os.path.join(a.data, conv, f"speaker_{spk}_transcript.json")))
            prov[(conv, spk)] = [(w["start"], w["end"], w["word"]) for w in d.get("words", [])]
        return prov[(conv, spk)]

    info = {}
    for sid, r in rows.items():
        tgp = os.path.join(al, f"{r['conv']}_{r['spk']}", sid + ".TextGrid")
        dur = r["end"] - r["start"]
        if not os.path.exists(tgp) or dur > a.max_dur or dur < 3 or len(r["text"].split()) < 6:
            continue
        tg = textgrid.openTextgrid(tgp, includeEmptyIntervals=False)
        mw = [(e.start, e.end, e.label) for e in tg.getTier("words").entries]
        pw = [(s - r["start"], e - r["start"], w) for s, e, w in provided(r["conv"], r["spk"])
              if r["start"] - 0.2 <= s < r["end"]]
        sm = difflib.SequenceMatcher(a=[n(w[2]) for w in mw], b=[n(w[2]) for w in pw], autojunk=False)
        diffs = [pw[b.b + i][0] - mw[b.a + i][0] for b in sm.get_matching_blocks() for i in range(b.size)]
        info[sid] = {"tg": tg, "pw": pw, "dur": dur,
                     "med_ms": round(1000 * st.median(diffs)) if diffs else None,
                     "mad_ms": round(1000 * st.median([abs(d) for d in diffs])) if diffs else None}

    rng = random.Random(0)
    trusted = [s for s in info if rows[s]["status"] == "trusted" and info[s]["mad_ms"] is not None]
    flagged = [s for s in info if rows[s]["status"].startswith("flag")]
    pick = rng.sample(trusted, min(a.n_random, len(trusted)))
    rest = sorted((s for s in trusted if s not in pick), key=lambda s: -info[s]["mad_ms"])
    pick_w = rest[: a.n_worst]
    pick_f = rng.sample(flagged, min(a.n_flagged, len(flagged)))

    sc = os.path.join(a.out, "spotcheck")
    shutil.rmtree(sc, ignore_errors=True)
    os.makedirs(sc)
    idx = ["file\tgroup\tstatus\tdur_s\tmedian(provided-mfa start) ms\tmedian |diff| ms\tconv\tspk\tseg_start_s"]
    for k, (sid, grp) in enumerate([(s, "random_trusted") for s in pick] + [(s, "worst_timing_trusted") for s in pick_w]
                                   + [(s, "flagged") for s in pick_f], 1):
        r, x = rows[sid], info[sid]
        name = f"{k:02d}_{sid}"
        shutil.copy(os.path.join(a.out, "mfa", "corpus", f"{r['conv']}_{r['spk']}", sid + ".wav"),
                    os.path.join(sc, name + ".wav"))
        dur = x["tg"].maxTimestamp
        out = textgrid.Textgrid()
        for tname, new in (("words", "mfa_words"), ("phones", "mfa_phones")):
            t = x["tg"].getTier(tname)
            out.addTier(textgrid.IntervalTier(new, [(e.start, e.end, e.label) for e in t.entries], 0, dur))
        pw, last = [], 0.0
        for s, e, w in x["pw"]:                       # clip to the segment and remove overlaps
            s, e = max(s, last, 0.0), min(e, dur)
            if e - s > 0.005:
                pw.append((s, e, w))
                last = e
        out.addTier(textgrid.IntervalTier("provided_words", pw, 0, dur))
        out.addTier(textgrid.IntervalTier("nemotron_text", [(0, dur, r["text"])], 0, dur))
        out.addTier(textgrid.IntervalTier("provided_text", [(0, dur, segs[sid].get("provided_text") or "")], 0, dur))
        out.save(os.path.join(sc, name + ".TextGrid"), format="long_textgrid", includeBlankSpaces=True)
        idx.append(f"{name}\t{grp}\t{r['status']}\t{x['dur']:.1f}\t{x['med_ms']}\t{x['mad_ms']}\t{r['conv']}\t{r['spk']}\t{r['start']}")
    open(os.path.join(sc, "index.tsv"), "w").write("\n".join(idx) + "\n")
    with tarfile.open(os.path.join(a.out, "spotcheck.tar.gz"), "w:gz") as tf:
        tf.add(sc, arcname="spotcheck")
    print("\n".join(idx))


if __name__ == "__main__":
    main()
