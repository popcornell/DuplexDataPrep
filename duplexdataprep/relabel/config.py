"""`relabel:` section of a corpus config, with the defaults the pilot settled on."""

from __future__ import annotations

from pathlib import Path

from ..core.config import deep_update

DEFAULTS = {
    "out": None,                 # run root; shards live in <out>/shard_XX
    "n_shards": 16,
    "shard_lists": None,         # dir of shard_XX.txt (one session id per line); else round-robin
    "audio": None,               # raw | restored; default: audio.use
    "segment": {"max_seg": 30.0, "merge_gap": 0.3, "split_gap": 2.0, "pad": 0.1},
    "nemotron": {"model": "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B",
                 "url": "http://127.0.0.1:8000/v1", "workers": 64, "prompt": "verbatim"},
    "granite": {"model": "ibm-granite/granite-speech-5.0-2b", "batch": 16, "max_new_tokens": 400},
    "filter": {"thr": 0.10, "dup_thr": 0.20},
    "split": {"min_pause": 0.5},
    "finalize": {"max_drift_ms": 200.0},
    "dnsmos_csv": None,          # default <out>/dnsmos_speech_streams.csv
    "min_ovr": 2.75,
    "export_dir": None,          # default <out>
    "omniio_dir": None,          # default <out>/omniio
}


def relabel_config(source) -> dict:
    cfg = deep_update(DEFAULTS, source.config.get("relabel") or {})
    if not cfg["out"]:
        raise ValueError(f"{source.name}: relabel.out is not set in "
                         f"{source.config.get('_config_path')}")
    cfg["out"] = Path(cfg["out"])
    cfg["audio"] = cfg["audio"] or source.audio_use
    cfg["dnsmos_csv"] = Path(cfg["dnsmos_csv"] or cfg["out"] / "dnsmos_speech_streams.csv")
    cfg["export_dir"] = Path(cfg["export_dir"] or cfg["out"])
    cfg["omniio_dir"] = Path(cfg["omniio_dir"] or cfg["out"] / "omniio")
    return cfg


def shard_dir(cfg, i: int) -> Path:
    return cfg["out"] / f"shard_{i:02d}"


def shard_dirs(cfg, shards=None) -> list[Path]:
    ids = range(cfg["n_shards"]) if shards is None else shards
    return [shard_dir(cfg, i) for i in ids]
