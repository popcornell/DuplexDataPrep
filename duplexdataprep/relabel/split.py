"""Stage 5: split segments at reference pauses into MFA pieces; one wav + one TextGrid per stream.

For each non-empty segment in filtered.jsonl:
  1. reference words inside the segment give the pauses: gap between word i end
     and word i+1 start >= min_pause
  2. the (cleaned Nemotron) text is mapped onto the reference words by sequence
     alignment; a pause becomes a cut only if reference words i and i+1 match
     ADJACENT Nemotron words j and j+1, so the text on each side is unambiguous
  3. audio is cut at the middle of the pause
Splitting took drifting segments from 4.8 % to 2.1 % of audio on the pilot.

Writes mfa/corpus_stream/<stream>.{wav,TextGrid} (the wav hard-linked from
the 16 kHz copy of the `mfa` audio variant, pieces as TextGrid intervals on a tier named after the stream, so
MFA adapts per stream) and mfa/split_map_stream.jsonl. One file pair per
stream keeps the file count low (group quota). Needs praatio + soundfile (mfa env).
"""

from __future__ import annotations

import difflib
import json
import os
import re
import shutil

from .common import load_streams, read_jsonl, wav16k

norm = lambda w: re.sub(r"[^a-z']", "", w.lower())  # noqa: E731


def write_stream_corpus(run, corpus, pieces, variant):
    import soundfile as sf
    from praatio import textgrid
    by = {}
    for p in pieces:
        by.setdefault(p["stream"], []).append(p)
    for stream, ps in by.items():
        src = wav16k(run, stream, variant)
        dst = corpus / f"{stream}.wav"
        if not dst.exists():
            os.link(src, dst)
        dur = sf.info(str(src)).duration
        iv, last = [], 0.0
        for p in sorted(ps, key=lambda p: p["start"]):
            s, e = max(p["start"], last), min(p["end"], dur)
            if e - s < 0.05:
                continue
            iv.append((round(s, 3), round(e, 3), p["text"]))
            last = e
        tg = textgrid.Textgrid()
        tg.addTier(textgrid.IntervalTier(stream, iv, 0, dur))
        tg.save(str(corpus / f"{stream}.TextGrid"), format="long_textgrid", includeBlankSpaces=True)


def split_shard(run, cfg, variant="raw", log=print) -> dict:
    min_pause = float(cfg["min_pause"])
    rows = [r for r in read_jsonl(run / "filtered.jsonl") if r["text"].split()]
    streams = load_streams(run)
    corpus = run / "mfa" / "corpus_stream"
    if corpus.exists():
        shutil.rmtree(corpus)
    corpus.mkdir(parents=True)
    ref = {k: [(w[0], w[1], norm(w[2])) for w in st["words"]] for k, st in streams.items()}
    pieces, n_cut, n_skipped = [], 0, 0
    for r in rows:
        pw = [w for w in ref[r["stream"]] if r["start"] <= w[0] < r["end"] and w[2]]
        nw = r["text"].split()
        cuts = []  # (cut time, nemotron index where the next piece starts)
        if len(pw) >= 2:
            sm = difflib.SequenceMatcher(a=[w[2] for w in pw], b=[norm(w) for w in nw], autojunk=False)
            p2n = {}
            for b in sm.get_matching_blocks():
                for i in range(b.size):
                    p2n[b.a + i] = b.b + i
            for i in range(len(pw) - 1):
                if pw[i + 1][0] - pw[i][1] < min_pause:
                    continue
                if i in p2n and i + 1 in p2n and p2n[i + 1] == p2n[i] + 1:
                    cuts.append(((pw[i][1] + pw[i + 1][0]) / 2, p2n[i + 1]))
                    n_cut += 1
                else:
                    n_skipped += 1
        bounds = [r["start"]] + [c[0] for c in cuts] + [r["end"]]
        idx = [0] + [c[1] for c in cuts] + [len(nw)]
        for k in range(len(bounds) - 1):
            text = " ".join(nw[idx[k]: idx[k + 1]])
            if text:
                pieces.append({"piece": f"{r['id']}_p{k:02d}", "seg": r["id"], "stream": r["stream"],
                               "start": bounds[k], "end": bounds[k + 1], "text": text})
    write_stream_corpus(run, corpus, pieces, variant)
    with open(run / "mfa" / "split_map_stream.jsonl", "w") as f:
        for p in pieces:
            f.write(json.dumps(p) + "\n")
    durs = sorted(p["end"] - p["start"] for p in pieces) or [0.0]
    log(f"{len(rows)} segments -> {len(pieces)} pieces; cuts made {n_cut}, pauses not cut "
        f"(ambiguous text) {n_skipped}; piece duration median {durs[len(durs) // 2]:.1f} s, "
        f"p90 {durs[9 * len(durs) // 10]:.1f} s, max {durs[-1]:.1f} s", flush=True)
    return {"run": str(run), "audio": variant, "segments": len(rows), "pieces": len(pieces), "cuts": n_cut,
            "pauses_not_cut": n_skipped}
