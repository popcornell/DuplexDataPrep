"""Shared I/O for the relabel stages: JSONL, the per-shard stream table, 16 kHz audio.

16 kHz copies live in `<shard>/audio16k_<variant>/<stream>.wav`, one directory
per audio variant a stage uses. Runs written before per-stage audio had one
variant and a string `audio` in the stream table; their copies are
`<shard>/audio16k/<stream>.wav` and every variant resolves to them.
"""

from __future__ import annotations

import functools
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


@functools.lru_cache(maxsize=None)
def single_variant_run(run: str) -> bool:
    """True for runs with one audio variant: older stream tables (string
    `audio`) and the standalone openyap-relabel runs (no stream table)."""
    p = streams_path(Path(run))
    if not p.exists():
        return True
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                return isinstance(json.loads(ln)["audio"], str)
    return False


def check_variants(run: Path, cfg) -> None:
    """Refuse per-stage audio on a run whose stream table has one variant."""
    used = set(cfg["audio"].values())
    if len(used) > 1 and single_variant_run(str(run)):
        raise SystemExit(f"{run}: the stream table has one audio variant but relabel.audio asks for "
                         f"{sorted(used)}; rebuild it with `relabel streams --overwrite`")


def source_audio(st: dict, variant: str) -> str:
    """Original-rate audio of a stream-table row for one variant."""
    a = st["audio"]
    if isinstance(a, str):
        return a
    if variant not in a:
        raise SystemExit(f"{st['stream']}: no {variant!r} audio in the stream table (has {sorted(a)}); "
                         "rebuild it with `relabel streams --overwrite`")
    return a[variant]


def audio16k_dir(run: Path, variant: str) -> Path:
    run = Path(run)
    return run / "audio16k" if single_variant_run(str(run)) else run / f"audio16k_{variant}"


def wav16k(run: Path, stream: str, variant: str) -> Path:
    return audio16k_dir(run, variant) / f"{stream}.wav"


class StreamAudio:
    """Cache whole 16 kHz streams of one variant in memory and cut segments from them."""

    def __init__(self, run: Path, variant: str):
        self.run = Path(run)
        self.variant = variant
        self._cache: dict = {}

    def get(self, seg: dict):
        import soundfile as sf
        key = seg["stream"]
        if key not in self._cache:
            self._cache[key], _ = sf.read(str(wav16k(self.run, key, self.variant)), dtype="float32")
        a = self._cache[key]
        return a[int(seg["start"] * SR): int(seg["end"] * SR)]

    def wav_bytes(self, seg: dict) -> bytes:
        import soundfile as sf
        buf = io.BytesIO()
        sf.write(buf, self.get(seg), SR, format="WAV", subtype="PCM_16")
        return buf.getvalue()
