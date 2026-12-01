"""`relabel:` section of a corpus config, with the defaults the pilot settled on.

Modularity:

  audio   one variant (raw | restored) for every stage, or one per role:
              segment  the 16 kHz copy VAD runs on
              asr      what Nemotron and Granite hear
              mfa      what MFA aligns
              dnsmos   what `duplexdataprep dnsmos` scores (original rate)
              export   the Lhotse recordings and the OMNIIO streams/clips
          Missing roles take `audio.use`. Restored audio is sample exact
          against the raw file, so segment times carry over between variants.
  stages  granite: false   no cross check; the filter votes with the reference only
          mfa: false       no split/G2P/MFA; final = text status, no word times
          dnsmos: false    no DNSMOS job; export and omniio keep every stream
"""

from __future__ import annotations

from pathlib import Path

from ..core.config import deep_update

DEFAULTS = {
    "out": None,                 # run root; shards live in <out>/shard_XX
    "n_shards": 16,
    "shard_lists": None,         # dir of shard_XX.txt (one session id per line); else round-robin
    "audio": None,               # raw | restored, or {role: variant}; default: audio.use
    "stages": {"granite": True, "mfa": True, "dnsmos": True},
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


ROLES = ("segment", "asr", "mfa", "dnsmos", "export")
VARIANTS = ("raw", "restored")


def audio_roles(value, default: str) -> dict[str, str]:
    """`relabel.audio` (None, a variant, or {role: variant}) -> {role: variant}."""
    if value is None or isinstance(value, str):
        roles = {r: value or default for r in ROLES}
    elif isinstance(value, dict):
        unknown = set(value) - set(ROLES)
        if unknown:
            raise ValueError(f"relabel.audio: unknown roles {sorted(unknown)}; roles are {list(ROLES)}")
        roles = {r: value.get(r) or default for r in ROLES}
    else:
        raise ValueError(f"relabel.audio must be a variant or a mapping, not {value!r}")
    bad = {r: v for r, v in roles.items() if v not in VARIANTS}
    if bad:
        raise ValueError(f"relabel.audio: variants must be one of {VARIANTS}, got {bad}")
    return roles


def copy_variants(cfg) -> list[str]:
    """Variants that need a 16 kHz copy in the shard (everything but dnsmos,
    which reads the original files)."""
    a = cfg["audio"]
    roles = ["segment", "asr", "export"] + (["mfa"] if cfg["stages"]["mfa"] else [])
    return sorted({a[r] for r in roles})


def relabel_config(source) -> dict:
    cfg = deep_update(DEFAULTS, source.config.get("relabel") or {})
    if not cfg["out"]:
        raise ValueError(f"{source.name}: relabel.out is not set in "
                         f"{source.config.get('_config_path')}")
    cfg["out"] = Path(cfg["out"])
    cfg["audio"] = audio_roles(cfg["audio"], source.audio_use)
    unknown = set(cfg["stages"]) - {"granite", "mfa", "dnsmos"}
    if unknown:
        raise ValueError(f"relabel.stages: unknown stages {sorted(unknown)} (granite, mfa, dnsmos)")
    cfg["stages"] = {k: bool(v) for k, v in cfg["stages"].items()}
    cfg["dnsmos_csv"] = Path(cfg["dnsmos_csv"] or cfg["out"] / "dnsmos_speech_streams.csv")
    cfg["export_dir"] = Path(cfg["export_dir"] or cfg["out"])
    cfg["omniio_dir"] = Path(cfg["omniio_dir"] or cfg["out"] / "omniio")
    return cfg


def shard_dir(cfg, i: int) -> Path:
    return cfg["out"] / f"shard_{i:02d}"


def shard_dirs(cfg, shards=None) -> list[Path]:
    ids = range(cfg["n_shards"]) if shards is None else shards
    return [shard_dir(cfg, i) for i in ids]
