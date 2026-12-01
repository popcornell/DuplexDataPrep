"""Stage 0: corpus channels -> one stream table per shard.

Shards group whole sessions (both sides of a conversation, every close-talk
mic of a meeting), because the filter's partner check compares a stream with
the other streams of its session. Membership is round-robin over session
order, or read from `relabel.shard_lists` (`shard_XX.txt`, one session id per
line), which reproduces the shards of an earlier run.

`audio` in each row maps every variant some stage uses (`relabel.audio`) to its
original-rate file. All of them must exist: a restored variant needs
`duplexdataprep restore` first.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from .common import streams_path, write_jsonl
from .config import copy_variants, shard_dir


def _shard_map(cfg) -> dict[str, int] | None:
    d = cfg.get("shard_lists")
    if not d:
        return None
    out = {}
    for i in range(cfg["n_shards"]):
        p = Path(d) / f"shard_{i:02d}.txt"
        for ln in open(p):
            sid = ln.split("\t")[0].strip()
            if sid and not sid.startswith("#"):
                out[sid] = i
    return out


def pseudo_words(turns) -> list[list]:
    """Turns only: every token spans its whole turn. Pauses between turns stay
    pauses; nothing inside a turn looks like one."""
    return [[round(s, 3), round(e, 3), w] for s, e, t in turns for w in t.split()]


def write_streams(source, cfg, limit=0, overwrite=False, log=print) -> dict:
    fixed = _shard_map(cfg)
    order: dict[str, int] = {}
    by_shard: dict[int, list] = defaultdict(list)
    unlisted = set()
    variants = copy_variants(cfg)
    missing: dict[str, list] = defaultdict(list)
    for ch in source.channels(limit=limit, audio="raw"):
        sess = ch.conversation
        if fixed is not None:
            if sess not in fixed:
                unlisted.add(sess)
                continue
            i = fixed[sess]
        else:
            i = order.setdefault(sess, len(order)) % cfg["n_shards"]
        audio = {v: str(ch.audio_path if v == "raw" else source.restored_path(ch.file_id))
                 for v in variants}
        for v, path in audio.items():
            if not Path(path).exists():
                missing[v].append(path)
        timed = bool(ch.words)
        words = ([[s, e, w] for s, e, w in ch.words] if timed else pseudo_words(ch.turns))
        by_shard[i].append({"stream": ch.file_id, "session": sess, "speaker": ch.speaker,
                            "group": ch.group, "audio": audio,
                            "duration": ch.duration, "timed": timed, "words": words})
    if missing:
        raise SystemExit("missing audio: " + "; ".join(
            f"{v}: {len(p)} files, e.g. {p[0]}" for v, p in sorted(missing.items()))
            + (" (run `duplexdataprep restore` first)" if "restored" in missing else ""))
    written = {}
    for i, rows in sorted(by_shard.items()):
        d = shard_dir(cfg, i)
        d.mkdir(parents=True, exist_ok=True)
        p = streams_path(d)
        if p.exists() and not overwrite:
            log(f"[relabel] {p} exists, kept (--overwrite to rebuild)", flush=True)
            continue
        written[d.name] = write_jsonl(p, rows)
    stats = {"corpus": source.name, "audio": cfg["audio"], "variants": variants, "out": str(cfg["out"]),
             "shards": len(by_shard), "streams": sum(map(len, by_shard.values())),
             "written": written, "untimed_streams": sum(not r["timed"] for v in by_shard.values() for r in v),
             "sessions_not_in_shard_lists": len(unlisted)}
    log(f"[relabel] {stats['streams']} streams in {stats['shards']} shards", flush=True)
    return stats
