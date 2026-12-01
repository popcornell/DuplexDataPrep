#!/usr/bin/env python3
"""Pick pilot conversations spanning crosstalk situations.

Crosstalk proxy per stream: `silent_while_partner_spoke_pct` from speaker_{a,b}_meta.json
(0 = mic never silent while the partner talks -> bleed and/or constant noise; ~1/3 of all streams).
Corpus stats (2026-11-06): per-stream quantiles 10..90% = 0,0,0,0.2,5.5,32,54,66,77; median conv 0.5 h.

One conversation per situation, restricted to typical lengths (MIN_H..MAX_H), closest to the
target pair. Writes configs/pilot_conversations.txt.
"""
import glob
import json
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "configs", "pilot_conversations.txt")
MIN_H, MAX_H = 0.5, 0.85

# (label, target silent% for the two streams, order-independent)
SITUATIONS = [
    ("both_bleed", (0, 0)),
    ("one_bleed_one_clean", (0, 70)),
    ("both_moderate", (15, 25)),
    ("both_mostly_clean", (50, 60)),
    ("both_clean", (75, 80)),
]

rows = []
for d in sorted(glob.glob(os.path.join(DATA, "conv_*"))):
    m = json.load(open(os.path.join(d, "meta.json")))
    hours = m["duration_seconds"] / 3600
    if not MIN_H <= hours <= MAX_H:
        continue
    sil = tuple(
        json.load(open(os.path.join(d, f"speaker_{s}_meta.json")))["audio_metrics"]["silent_while_partner_spoke_pct"]
        for s in "ab"
    )
    rows.append((os.path.basename(d), hours, sil))

picked, total = [], 0.0
with open(OUT, "w") as f:
    for label, target in SITUATIONS:
        t = sorted(target)
        cid, hours, sil = min(
            (r for r in rows if r[0] not in picked),
            key=lambda r: sum(abs(a - b) for a, b in zip(sorted(r[2]), t)),
        )
        picked.append(cid)
        total += hours
        f.write(f"{cid}\t{label}\n")
        print(f"{cid}  {label:20s} silent%: a={sil[0]:5.1f} b={sil[1]:5.1f}  {hours:.2f} h")
print(f"total {total:.2f} h per stream, {2 * total:.2f} stream-hours -> {OUT}")
