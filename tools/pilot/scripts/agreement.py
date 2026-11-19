#!/usr/bin/env python3
"""Normalize all sources to MFA-style text and measure per-segment agreement.

Sources: provided labels, Nemotron (verbatim / nearmic prompts), Granite.
Normalization (for MFA): written->spoken via nemo_text_processing (only when digits/symbols occur),
lowercase, punctuation stripped (apostrophes kept), PII tags -> "<pii>".
Comparison-only canonicalization: spelling variants of fillers/backchannels and okay/alright
are merged so they do not count as disagreements.

Outputs (outputs/<run>/): agreement_segments.jsonl, report.md
"""
import argparse
import collections
import os
import re

import jiwer

from common import read_jsonl, run_dir, write_jsonl

PII_RE = re.compile(r"\[[A-Z_]+_\d+\]")
NEEDS_TN = re.compile(r"[\d$%&@+#/=€£]")
FILLERS = {"um", "uh", "hmm", "mhm", "uh-uh", "ah", "oh", "er"}

CANON = {  # comparison only
    **dict.fromkeys(["umm", "ummm", "uhm", "erm"], "um"),
    **dict.fromkeys(["uhh", "uhhh"], "uh"),
    **dict.fromkeys(["hm", "hmmm", "mm"], "hmm"),
    **dict.fromkeys(["mhmm", "mm-hmm", "mm-hm", "mmhmm", "mmhm", "uh-huh", "uhhuh", "mhm"], "mhm"),
    **dict.fromkeys(["mm-mm", "uh-uh", "nuh-uh"], "uh-uh"),
    "ok": "okay", "yea": "yeah",
}

_tn = None


def tn(text: str) -> str:
    global _tn
    if _tn is None:
        from nemo_text_processing.text_normalization.normalize import Normalizer
        cache = "/groups/gai51740/aci19134xt/cache/nemo_text_processing"
        os.makedirs(cache, exist_ok=True)
        _tn = Normalizer(input_case="cased", lang="en", cache_dir=cache)
    return _tn.normalize(text, punct_post_process=True)


def mfa_norm(text):
    """MFA-ready text (kept for the final labels)."""
    if text is None:
        return None
    t = PII_RE.sub(" PIITAG ", text).replace("’", "'").replace("‘", "'")
    if NEEDS_TN.search(t):
        try:
            t = tn(t)
        except Exception:
            pass
    t = t.lower().replace("piitag", "<pii>").replace("all right", "alright")
    t = re.sub(r"[^\w'<>\- ]+", " ", t)                      # drop punctuation except ' - <>
    toks = []
    for w in t.split():
        w = w.strip("'-")
        if not w:
            continue
        if "-" in w and w not in CANON:                       # split hyphenated words except fillers
            toks.extend(p for p in w.split("-") if p)
        else:
            toks.append(w)
    return " ".join(toks)


def canon(text):
    return None if text is None else " ".join(CANON.get(w, w) for w in text.split())


def edits(ref: str, hyp: str):
    r, h = ref.split(), hyp.split()
    if not r and not h:
        return 0, 0, 0, 0
    if not r:
        return 0, 0, len(h), 0
    if not h:
        return 0, len(r), 0, len(r)
    o = jiwer.process_words(ref, hyp)
    return o.substitutions, o.deletions, o.insertions, len(r)


def wer(e):
    s, d, i, n = e
    return (s + d + i) / n if n else (0.0 if i == 0 else float("inf"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="pilot")
    ap.add_argument("--convs", required=True, help="tsv: conv_id<TAB>label")
    args = ap.parse_args()
    out = run_dir(args.run)
    labels = dict(ln.rstrip("\n").split("\t")[:2] for ln in open(args.convs) if "\t" in ln)

    segs = read_jsonl(os.path.join(out, "segments.jsonl"))
    srcs = {"provided": {s["id"]: s["provided_text"] for s in segs}}
    for name, fn in [("nemo", "hyp_nemotron_verbatim.jsonl"), ("nearmic", "hyp_nemotron_nearmic.jsonl"),
                     ("granite", "hyp_granite.jsonl")]:
        p = os.path.join(out, fn)
        srcs[name] = {r["id"]: r.get("text") for r in read_jsonl(p)} if os.path.exists(p) else {}

    PAIRS = [("nemo", "provided"), ("nemo", "granite"), ("granite", "provided"), ("nemo", "nearmic")]
    rows, failures = [], collections.Counter()
    for s in segs:
        r = dict(s)
        for name, d in srcs.items():
            txt = d.get(s["id"])
            if txt is None:
                failures[name] += 1
            r[f"{name}_mfa"] = mfa_norm(txt)
        for a, b in PAIRS:
            ca, cb = canon(r[f"{a}_mfa"]), canon(r[f"{b}_mfa"])
            r[f"e_{a}_{b}"] = None if ca is None or cb is None else edits(ca, cb)
        rows.append(r)
    write_jsonl(os.path.join(out, "agreement_segments.jsonl"), rows)

    # ---------------- report ----------------
    L = [f"# Pilot agreement report ({args.run})", "",
         f"segments: {len(rows)}, audio: {sum(r['end']-r['start'] for r in rows)/3600:.2f} h; "
         f"missing outputs: {dict(failures) or 'none'}; segments with PII tags: {sum(r['has_pii_tag'] for r in rows)}", ""]

    def corpus_wer(rs, key):
        tot = [0, 0, 0, 0]
        for r in rs:
            if r[key] is not None:
                tot = [x + y for x, y in zip(tot, r[key])]
        return wer(tot) * 100, tot

    groups = [("ALL", rows)] + [(f"{labels.get(c, '')} ({c})", [r for r in rows if r["conv"] == c])
                                for c in dict.fromkeys(r["conv"] for r in rows)]
    L += ["## Corpus-level WER between sources (%; first = reference)", "",
          "| group | nemo→provided | nemo→granite | granite→provided | nemo→nearmic |", "|---|---|---|---|---|"]
    for g, rs in groups:
        L.append(f"| {g} | " + " | ".join(f"{corpus_wer(rs, f'e_{a}_{b}')[0]:.1f}" for a, b in PAIRS) + " |")

    L += ["", "## Error breakdown, ALL (S / D / I / ref words)", ""]
    for a, b in PAIRS:
        w, (S, D, I, N) = corpus_wer(rows, f"e_{a}_{b}")
        L.append(f"- {a} vs {b}: S={S} D={D} I={I} N={N}  (WER {w:.1f}%)")

    L += ["", "## Words and fillers per source (ALL)", "", "| source | words | fillers | per 100 words |", "|---|---|---|---|"]
    for name in srcs:
        toks = [w for r in rows for w in canon(r[f"{name}_mfa"] or "").split()]
        nf = sum(w in FILLERS for w in toks)
        L.append(f"| {name} | {len(toks)} | {nf} | {100*nf/max(1,len(toks)):.2f} |")

    L += ["", "## Share of segments / audio where Nemotron and Granite agree", "",
          "| WER(nemo, granite) ≤ | segments % | audio % |", "|---|---|---|"]
    valid = [r for r in rows if r["e_nemo_granite"] is not None]
    tot_audio = sum(r["end"] - r["start"] for r in valid) or 1
    for th in (0.0, 0.05, 0.10, 0.20, 0.30):
        ok = [r for r in valid if wer(r["e_nemo_granite"]) <= th]
        L.append(f"| {th:.2f} | {100*len(ok)/max(1,len(valid)):.1f} | {100*sum(r['end']-r['start'] for r in ok)/tot_audio:.1f} |")

    def show(title, key, n=12):
        L.extend(["", f"## {title}", ""])
        cand = [r for r in rows if r[key] is not None and sum(r[key][:3]) > 0]
        cand.sort(key=lambda r: -sum(r[key][:3]))
        for r in cand[:n]:
            L.append(f"**{r['id']}** [{r['start']:.1f}-{r['end']:.1f}s] edits={sum(r[key][:3])}")
            for name in ("provided", "nemo", "nearmic", "granite"):
                L.append(f"- {name}: {r[f'{name}_mfa']}")
            L.append("")

    show("Largest Nemotron vs Granite disagreements", "e_nemo_granite")
    show("Largest Nemotron vs provided disagreements", "e_nemo_provided")
    show("Largest verbatim vs nearmic differences (bleed suppression?)", "e_nemo_nearmic")

    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L[:40]))


if __name__ == "__main__":
    main()
