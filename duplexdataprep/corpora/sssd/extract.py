"""SSSD release -> duplex layout (port of openyap-relabel's prepare_sssd.py).

In:  <release>/original_16kHz/<rec>_mixed.flac      16 kHz stereo, one speaker per channel
     <release>/lhotse_manifests/supervisions.jsonl.gz  per-channel Parakeet-v3 words + global speaker id
Out: <root>/<rec>/speaker_{a,b}.flac                16 kHz mono (ch0 -> a, ch1 -> b)
     <root>/<rec>/speaker_{a,b}_transcript.json     {"words": [{word, start, end, type}]}
     <root>/<rec>/meta.json                         speaker ids per side (written last = done marker)

`release` and `root` come from the config (`release:`, `root:`).
"""

from __future__ import annotations

import collections
import json
import os
from multiprocessing import Pool
from pathlib import Path

from ...core.manifests import load_jsonl


def _write_conv(job):
    import soundfile as sf

    rec, src, out, words, spk_ids, overwrite = job
    d = os.path.join(out, rec)
    os.makedirs(d, exist_ok=True)
    done = os.path.join(d, "meta.json")
    if os.path.exists(done) and not overwrite:
        return rec, "cached"
    a, sr = sf.read(src, dtype="int16", always_2d=True)
    if a.shape[1] != 2:
        return rec, f"expected stereo, got {a.shape[1]} channels"
    for ch, side in ((0, "a"), (1, "b")):
        sf.write(os.path.join(d, f"speaker_{side}.flac"), a[:, ch], sr, subtype="PCM_16")
        w = sorted(words.get(ch, []), key=lambda x: x["start"])
        with open(os.path.join(d, f"speaker_{side}_transcript.json"), "w") as fh:
            json.dump({"words": w, "source": "parakeet-v3 (SSSD pseudo labels)"}, fh)
    with open(done, "w") as fh:
        json.dump({"rec": rec, "sr": sr, "duration": len(a) / sr,
                   "speaker_a": spk_ids.get(0), "speaker_b": spk_ids.get(1)}, fh)
    return rec, "ok"


def extract(source, jobs=8, limit=0, overwrite=False, report=None, log=print, **_) -> dict:
    release = Path(source.config["release"])
    out = str(source.root)
    words = collections.defaultdict(lambda: collections.defaultdict(list))
    spk = collections.defaultdict(dict)
    for s in load_jsonl(release / "lhotse_manifests" / "supervisions.jsonl.gz"):
        rec, ch = s["recording_id"], s["channel"]
        spk[rec][ch] = s["speaker"]
        for w, st, du, *_ in (s.get("alignment") or {}).get("word", []):
            words[rec][ch].append({"word": w, "start": round(st, 3),
                                   "end": round(st + du, 3), "type": "word"})
    recs = sorted(words)[: limit or None]
    todo = [(r, str(release / "original_16kHz" / f"{r}_mixed.flac"), out,
             dict(words[r]), spk[r], overwrite) for r in recs]
    missing = [j[0] for j in todo if not os.path.exists(j[1])]
    todo = [j for j in todo if os.path.exists(j[1])]
    counts: dict[str, int] = collections.Counter()
    bad = []
    with Pool(jobs) as pool:
        for i, (rec, st) in enumerate(pool.imap_unordered(_write_conv, todo), 1):
            counts[st if st in ("ok", "cached") else "failed"] += 1
            if st not in ("ok", "cached"):
                bad.append((rec, st))
            if i % 100 == 0:
                log(f"[sssd] extract {i}/{len(todo)}", flush=True)
    stats = {"conversations": len(todo), "counts": dict(counts), "missing_audio": missing[:50],
             "n_missing_audio": len(missing), "failures": bad[:50], "root": out}
    if report:
        Path(report).write_text(json.dumps(stats, indent=2))
    return stats
