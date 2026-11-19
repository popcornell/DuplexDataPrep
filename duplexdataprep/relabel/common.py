"""Shared I/O for the relabel stages: JSONL, the per-shard stream table, 16 kHz audio."""

from __future__ import annotations

import gzip
import io
import json
import os
from pathlib import Path

SR = 16000


def read_jsonl(path) -> list[dict]:
    path = str(path)
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def write_jsonl(path, rows) -> int:
    path = str(path)
    tmp = path + ".tmp"
    op = gzip.open if path.endswith(".gz") else open
    n = 0
    with op(tmp, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    os.replace(tmp, path)
    return n


def streams_path(run: Path) -> Path:
    return Path(run) / "streams.jsonl.gz"


def load_streams(run: Path) -> dict[str, dict]:
    p = streams_path(run)
    if not p.exists():
        raise FileNotFoundError(f"{p} not found -- run `duplexdataprep relabel streams` first")
    return {s["stream"]: s for s in read_jsonl(p)}


def load_segments(run: Path, name: str = "segments.jsonl") -> list[dict]:
    rows = read_jsonl(Path(run) / name)
    if rows and "stream" not in rows[0]:
        raise SystemExit(f"{run}/{name} is a standalone openyap-relabel run (rows keyed conv/spk); "
                         "only `summary`, `dnsmos-filter` and `export` read those")
    return rows


def wav16k(run: Path, stream: str) -> Path:
    return Path(run) / "audio16k" / f"{stream}.wav"


class StreamAudio:
    """Cache whole 16 kHz streams in memory and cut segments from them."""

    def __init__(self, run: Path):
        self.run = Path(run)
        self._cache: dict = {}

    def get(self, seg: dict):
        import soundfile as sf
        key = seg["stream"]
        if key not in self._cache:
            self._cache[key], _ = sf.read(str(wav16k(self.run, key)), dtype="float32")
        a = self._cache[key]
        return a[int(seg["start"] * SR): int(seg["end"] * SR)]

    def wav_bytes(self, seg: dict) -> bytes:
        import soundfile as sf
        buf = io.BytesIO()
        sf.write(buf, self.get(seg), SR, format="WAV", subtype="PCM_16")
        return buf.getvalue()
