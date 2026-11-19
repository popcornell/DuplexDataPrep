"""Fisher on ABCI: an MFA cut manifest + Sidon audio -> recordings/supervisions.

ABCI has no copy of the Fisher turn tables, only the output of the Delta MFA
pipeline (`fisher_cuts_mfa_utt_filt.jsonl.gz`: one MonoCut per utterance,
alignment in absolute time) and the Sidon-restored 24 kHz sides
(`fisher_wavs_sidon_24k/<NNN>/<rid>-{A,B}.flac`). This writes the two manifests
the Fisher adapter reads, pointing at the ABCI audio:

    recordings     one per conversation, channel 0 = side A, 1 = side B
    supervisions   one per utterance, `alignment.word` kept (phones dropped)

The cuts are the *filtered* set, so utterances dropped on Delta are absent; the
relabel pipeline does not depend on them (VAD finds the speech), but the old
prep/collect path only sees what survived the filter.

    duplexdataprep manifest fisher        # with `from_cuts:` in the config
"""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

from ...core.manifests import load_jsonl, write_jsonl
from ..duplex.manifest import flac_info

SIDES = {"A": 0, "B": 1}


def build_from_cuts(source, limit=0, report=None, log=print, **_) -> dict:
    fc = source.config["from_cuts"]
    audio_dir = Path(fc["audio_dir"])
    index = {}
    for dirpath, _, files in os.walk(audio_dir):
        for f in files:
            if f.endswith(".flac"):
                index[f[: -len(".flac")]] = Path(dirpath) / f
    log(f"[fisher] {len(index)} audio files under {audio_dir}", flush=True)

    recs, sups, skipped = {}, [], Counter()
    for c in load_jsonl(fc["cuts"]):
        rid = c["recording"]["id"]
        if rid not in recs:
            if limit and len(recs) >= limit:
                continue
            paths = {ch: index.get(f"{rid}-{side}") for side, ch in SIDES.items()}
            if any(p is None for p in paths.values()):
                skipped["missing_audio"] += 1
                recs[rid] = None
                continue
            infos = {ch: flac_info(p) for ch, p in paths.items()}
            sr = infos[0][0]
            n = max(i[2] for i in infos.values())
            recs[rid] = {"id": rid, "sampling_rate": sr, "num_samples": n,
                         "duration": n / sr, "channel_ids": [0, 1],
                         "sources": [{"type": "file", "channels": [ch], "source": str(p)}
                                     for ch, p in sorted(paths.items())]}
        if recs[rid] is None:
            continue
        for s in c["supervisions"]:
            sup = {"id": s["id"], "recording_id": rid,
                   "start": round(c["start"] + s["start"], 3), "duration": s["duration"],
                   "channel": s["channel"], "text": s["text"], "language": s.get("language", "English"),
                   "speaker": s.get("speaker")}
            words = (s.get("alignment") or {}).get("word")
            if words:
                sup["alignment"] = {"word": words}
            sups.append(sup)

    good = [r for r in recs.values() if r is not None]
    good.sort(key=lambda r: r["id"])
    sups.sort(key=lambda s: (s["recording_id"], s["channel"], s["start"]))
    m = source.config["manifests"]
    write_jsonl(m["recordings"], good)
    write_jsonl(m["supervisions"], sups)
    stats = {"recordings": len(good), "supervisions": len(sups), "skipped": dict(skipped),
             "hours_conversation": round(sum(r["duration"] for r in good) / 3600, 1),
             "outputs": {"recordings": m["recordings"], "supervisions": m["supervisions"]}}
    log(f"[fisher] {len(good)} recordings, {len(sups)} supervisions", flush=True)
    if report:
        Path(report).write_text(json.dumps(stats, indent=2))
    return stats
