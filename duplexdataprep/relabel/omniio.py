"""Final labels -> an OMNIIO archive (github.com/wavlab-speech/omniio, `omniio==0.1.2`).

Layout under `relabel.omniio_dir`:

    streams/blob_*.bin, streams/metadata.parquet
        one item per speaker stream, id = stream id: the 16 kHz mono copy of
        the `export` audio variant (relabel.audio.export), stored as 16 bit FLAC. Long form, so
        a duplex loader can cut any span; segment times are in stream seconds.
    clips/blob_*.bin, clips/metadata.parquet          (only with --clips)
        one item per kept segment (final == ok on a kept stream), id = segment id
    segments.parquet
        every segment: id, stream, session, speaker, recording_id, channel, start,
        end, final, text_status, drift_ms, text, words [{start, end, word}],
        stream_keep, in_clips
    streams.parquet
        every stream: id, session, speaker, recording_id, channel, duration,
        dnsmos_{sig,bak,ovr}, keep (OVRL >= relabel.min_ovr), segment/ok hours
    README.json
        provenance: corpus, config, run dir, audio variant, thresholds, commit

Segments and streams are two parquet files rather than a text archive, so the
file count stays at a few hundred bins per corpus (group quota). Rerunning
appends only ids missing from an archive. Reads standalone openyap-relabel runs
too (their 16 kHz copies are audio16k/<conv>_<spk>.wav).

Needs omniio, pyarrow, soundfile (the `absynth` env on ABCI).
"""

from __future__ import annotations

import datetime
import json
import subprocess
from pathlib import Path

from .common import wav16k
from .report import iter_final_runs, row_stream, stream_scores

CLIP_CHUNK_SAMPLES = 500_000_000      # ~8.7 h of 16 kHz audio per append (one or two bins)


def _wav(run, r, stream, variant):
    if "stream" not in r:       # standalone openyap-relabel run
        return Path(run) / "audio16k" / f"{r['conv']}_{r['spk']}.wav"
    return wav16k(run, stream, variant)


def _existing(archive):
    p = Path(archive) / "metadata.parquet"
    if not p.exists():
        return set()
    import pyarrow.parquet as pq
    return set(pq.read_table(p, columns=["id"]).column("id").to_pylist())


def _commit():
    try:
        return subprocess.run(["git", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def write_omniio(source, cfg, clips=False, workers=32, final_dir="final", log=print) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq
    import soundfile as sf
    from omniio.blob.blob import Blob

    out = Path(cfg["omniio_dir"])
    out.mkdir(parents=True, exist_ok=True)
    min_ovr = float(cfg["min_ovr"])
    variant = cfg["audio"]["export"]
    mos = None
    if not cfg["stages"]["dnsmos"]:
        log("[omniio] relabel.stages.dnsmos is false: stream keep is null", flush=True)
    else:
        try:
            mos = stream_scores(source, cfg)
        except FileNotFoundError:
            log(f"[omniio] no DNSMOS scores at {cfg['dnsmos_csv']}: stream keep is null", flush=True)
    chans = {ch.file_id: ch for ch in source.channels(audio=variant)}

    segs, streams, wavs = [], {}, {}
    for run, r in iter_final_runs(cfg, final_dir):
        stream = row_stream(source, r)
        st = streams.get(stream)
        if st is None:
            ch = chans.get(stream)
            try:
                rid, chan = source.stem_key(stream)
            except Exception:  # noqa: BLE001
                rid, chan = None, None
            m = (mos or {}).get(stream, {})
            keep = None if mos is None else (m.get("ovr") is not None and m["ovr"] >= min_ovr)
            st = streams[stream] = {
                "id": stream, "session": r.get("session") or r.get("conv"),
                "speaker": ch.speaker if ch else None, "recording_id": rid, "channel": chan,
                "duration": None, "dnsmos_sig": m.get("sig"), "dnsmos_bak": m.get("bak"),
                "dnsmos_ovr": m.get("ovr"), "keep": keep, "segment_hours": 0.0, "ok_hours": 0.0}
            wavs[stream] = _wav(run, r, stream, variant)
        dur = r["end"] - r["start"]
        st["segment_hours"] += dur / 3600
        if r["final"] == "ok":
            st["ok_hours"] += dur / 3600
        segs.append({"id": r["id"], "stream": stream, "session": st["session"], "speaker": st["speaker"],
                     "recording_id": st["recording_id"], "channel": st["channel"],
                     "start": r["start"], "end": r["end"], "final": r["final"],
                     "text_status": r["text_status"], "drift_ms": r["drift_ms"], "n_words": r["n_words"],
                     "text": r["text"], "words": [{"start": s, "end": e, "word": w} for s, e, w in r["words"]],
                     "stream_keep": st["keep"],
                     "in_clips": bool(clips and r["final"] == "ok" and st["keep"] is not False)})
    if not segs:
        raise SystemExit(f"no final labels under {cfg['out']}/shard_*/{final_dir}")
    missing = [s for s in streams if not wavs[s].exists()]
    if missing:
        raise SystemExit(f"{len(missing)} streams have no 16 kHz copy, e.g. {wavs[missing[0]]}")

    # ---- long-form streams
    done = _existing(out / "streams")
    todo = sorted(s for s in streams if s not in done)
    log(f"[omniio] {len(streams)} streams, {len(todo)} to archive -> {out / 'streams'}", flush=True)
    if todo:
        Blob(str(out / "streams"), modality="audio").append(
            [str(wavs[s]) for s in todo], ids=todo, num_workers=min(workers, len(todo)),
            progress=False, target_format="flac", target_bit_depth=16)
    for k, st in streams.items():
        st["duration"] = round(sf.info(str(wavs[k])).duration, 3)

    # ---- utterance clips (optional)
    if clips:
        done = _existing(out / "clips")
        want = [g for g in segs if g["in_clips"] and g["id"] not in done]
        log(f"[omniio] {sum(g['in_clips'] for g in segs)} clips, {len(want)} to archive", flush=True)
        blob = Blob(str(out / "clips"), modality="audio")
        by_stream = {}
        for g in want:
            by_stream.setdefault(g["stream"], []).append(g)
        items, ids, n = [], [], 0
        for i, (stream, gs) in enumerate(sorted(by_stream.items())):
            a, sr = sf.read(str(wavs[stream]), dtype="float32")
            for g in gs:
                x = a[int(g["start"] * sr): int(g["end"] * sr)]
                items.append((x, sr))
                ids.append(g["id"])
                n += len(x)
            if n >= CLIP_CHUNK_SAMPLES or i == len(by_stream) - 1:
                blob.append(items, ids=ids, num_workers=0, progress=False,
                            target_format="flac", target_bit_depth=16)
                items, ids, n = [], [], 0

    pq.write_table(pa.Table.from_pylist(segs), out / "segments.parquet")
    pq.write_table(pa.Table.from_pylist(sorted(streams.values(), key=lambda s: s["id"])), out / "streams.parquet")
    kept = [s for s in streams.values() if s["keep"] is not False]
    readme = {
        "corpus": source.name, "created": datetime.date.today().isoformat(),
        "config": source.config.get("_config_path"), "relabel_out": str(cfg["out"]),
        "audio_variant": variant, "audio_by_stage": cfg["audio"], "stages": cfg["stages"],
        "sample_rate": 16000, "format": "flac, 16 bit, mono",
        "min_ovr": min_ovr, "max_drift_ms": cfg["finalize"]["max_drift_ms"],
        "filter_thr": cfg["filter"]["thr"], "duplexdataprep_commit": _commit(),
        "streams": len(streams), "streams_kept": len(kept),
        "segments": len(segs), "segments_ok": sum(g["final"] == "ok" for g in segs),
        "ok_hours_in_kept_streams": round(sum(s["ok_hours"] for s in kept), 2),
        "clips": len(_existing(out / "clips")) if clips else 0,
        "use": "streams/ = long-form 16 kHz streams (id = stream); segments.parquet times are seconds in "
               "the stream; take final == 'ok' on streams with keep == true",
    }
    (out / "README.json").write_text(json.dumps(readme, indent=2) + "\n")
    log(json.dumps(readme, indent=2), flush=True)
    return readme

