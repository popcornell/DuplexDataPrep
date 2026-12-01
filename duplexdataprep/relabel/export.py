"""Final labels -> Lhotse recordings + supervisions, the input of `duplexdataprep cuts`.

Kept: segments whose `final` status is in `statuses` (default: ok) on streams
that pass the DNSMOS stream filter (OVRL >= relabel.min_ovr; no score = dropped;
`--no-dnsmos` or relabel.stages.dnsmos: false keeps every stream). One supervision per segment, in absolute
recording time, with the MFA words as `alignment.word` ([word, start,
duration, 1.0]) and the relabel flags under `custom`.

Recordings point at the `export` audio variant (relabel.audio.export) at its
original rate, one
recording per corpus recording with each speaker channel as a source, so
`cuts --recordings` takes this file directly (`--resample 16000` for 24 kHz
Sidon audio).

    <export_dir>/<corpus>_relabel_recordings.jsonl.gz
    <export_dir>/<corpus>_relabel_supervisions.jsonl.gz

Reads standalone openyap-relabel runs too (rows keyed conv/spk). Needs soundfile.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

from ..core.manifests import write_jsonl
from .report import iter_final, row_stream, stream_scores


def export(source, cfg, statuses=("ok",), use_dnsmos=True, final_dir="final", log=print) -> dict:
    import soundfile as sf

    chans = {ch.file_id: ch for ch in source.channels(audio=cfg["audio"]["export"])}
    keep = None
    if use_dnsmos and cfg["stages"]["dnsmos"]:
        min_ovr = float(cfg["min_ovr"])
        keep = {k for k, v in stream_scores(source, cfg).items()
                if v["ovr"] is not None and v["ovr"] >= min_ovr}

    sups, used, counts = [], collections.defaultdict(dict), collections.Counter()
    for r in iter_final(cfg, final_dir):
        stream = row_stream(source, r)
        if r["final"] not in statuses:
            counts[f"status_{r['final']}"] += 1
            continue
        if keep is not None and stream not in keep:
            counts["dnsmos_dropped"] += 1
            continue
        ch = chans.get(stream)
        if ch is None:
            counts["unknown_stream"] += 1
            continue
        rid, chan = source.stem_key(stream)
        used[rid][chan] = ch
        words = [[w, round(s, 3), round(e - s, 3), 1.0] for s, e, w in r["words"]]
        sups.append({"id": r["id"], "recording_id": rid, "start": round(r["start"], 3),
                     "duration": round(r["end"] - r["start"], 3), "channel": chan,
                     "text": " ".join(w[0] for w in words) or r["text"], "language": "English",
                     "speaker": ch.speaker, "alignment": {"word": words},
                     "custom": {"relabel_final": r["final"], "text_status": r["text_status"],
                                "drift_ms": r["drift_ms"]}})
        counts["kept"] += 1
    sups.sort(key=lambda s: (s["recording_id"], s["channel"], s["start"]))

    recs = []
    for rid in sorted(used):
        sources, info = [], None
        for chan, ch in sorted(used[rid].items()):
            sources.append({"type": "file", "channels": [chan], "source": str(ch.audio_path)})
            i = sf.info(str(ch.audio_path))
            info = info or (i.samplerate, i.frames)
        sr, n = info
        recs.append({"id": rid, "sources": sources, "sampling_rate": sr, "num_samples": n,
                     "duration": n / sr, "channel_ids": sorted(used[rid])})

    out = Path(cfg["export_dir"])
    out.mkdir(parents=True, exist_ok=True)
    paths = {"recordings": out / f"{source.name}_relabel_recordings.jsonl.gz",
             "supervisions": out / f"{source.name}_relabel_supervisions.jsonl.gz"}
    write_jsonl(paths["recordings"], recs)
    write_jsonl(paths["supervisions"], sups)
    stats = {"audio": cfg["audio"]["export"], "dnsmos_filter": keep is not None, "recordings": len(recs), "supervisions": len(sups),
             "hours": round(sum(s["duration"] for s in sups) / 3600, 1),
             "counts": dict(counts), "outputs": {k: str(v) for k, v in paths.items()}}
    log(json.dumps(stats, indent=2), flush=True)
    return stats
