"""Shared paths and I/O helpers for the OpenYAP relabel pipeline."""
import io
import json
import os

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("OY_DATA", os.path.join(ROOT, "data"))  # default -> OpenYAP conversations
OUTPUTS = os.environ.get("OY_OUT", os.path.join(ROOT, "outputs"))  # -> $WORK/openyap-relabel
SR = 16000


def run_dir(name: str) -> str:
    d = os.path.join(OUTPUTS, name)
    os.makedirs(d, exist_ok=True)
    return d


def read_conv_list(path: str) -> list[str]:
    return [ln.split("\t")[0].strip() for ln in open(path) if ln.strip() and not ln.startswith("#")]


def read_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def write_jsonl(path: str, rows) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def stream_wav16k(run: str, conv: str, spk: str) -> str:
    return os.path.join(run_dir(run), "audio16k", f"{conv}_{spk}.wav")


class SegmentAudio:
    """Cache whole 16 kHz streams in memory and cut segments from them."""

    def __init__(self, run: str):
        self.run = run
        self._cache: dict[tuple[str, str], np.ndarray] = {}

    def get(self, seg: dict) -> np.ndarray:
        key = (seg["conv"], seg["spk"])
        if key not in self._cache:
            self._cache[key], _ = sf.read(stream_wav16k(self.run, *key), dtype="float32")
        a = self._cache[key]
        return a[int(seg["start"] * SR): int(seg["end"] * SR)]

    def wav_bytes(self, seg: dict) -> bytes:
        buf = io.BytesIO()
        sf.write(buf, self.get(seg), SR, format="WAV", subtype="PCM_16")
        return buf.getvalue()
