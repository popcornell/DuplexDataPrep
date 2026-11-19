"""Corpus configuration: paths and parameters live in YAML, not in code.

Each corpus ships `duplexdataprep/corpora/<name>/<name>.yaml` with its manifest paths
and its knobs. Resolution order, first hit wins:

    1. an explicit path (CLI `--config`)
    2. $DUPLEXDATAPREP_<CORPUS>_CONFIG            e.g. DUPLEXDATAPREP_CANDOR_CONFIG
    3. $DUPLEXDATAPREP_CONFIG_DIR/<corpus>.yaml   a whole directory of overrides
    4. the packaged default

String values are passed through `expandvars`/`expanduser`, so a config can be
written against `$DUPLEXDATAPREP_DATA_ROOT` and moved between machines without edits.

A config may start from another one: `extends: <path>` (relative to the file
that says it) loads that file first and deep-merges this one over it, so a
site or run variant only lists what it changes.
"""

from __future__ import annotations

import os
from pathlib import Path


def _load_yaml(path: Path) -> dict:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - environment problem
        raise ImportError(
            "duplexdataprep reads corpus configs from YAML and needs PyYAML. "
            "On Delta: `conda activate mfa`, or `pip install pyyaml`."
        ) from exc
    with open(path, "rt", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def expand(obj):
    """Recursively expand $VARS and ~ in every string of a config tree."""
    if isinstance(obj, str):
        return os.path.expanduser(os.path.expandvars(obj))
    if isinstance(obj, dict):
        return {k: expand(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [expand(v) for v in obj]
    return obj


def deep_update(base: dict, other: dict) -> dict:
    """Merge `other` into a copy of `base`, recursing into nested dicts."""
    out = dict(base)
    for k, v in other.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def _load_extending(path: Path, depth: int = 0) -> dict:
    if depth > 8:
        raise ValueError(f"{path}: `extends` chain too deep")
    cfg = expand(_load_yaml(path))
    parent = cfg.pop("extends", None)
    if parent:
        base = _load_extending((Path(path).parent / parent).resolve(), depth + 1)
        cfg = deep_update(base, cfg)
    return cfg


def config_path(corpus: str, package_dir: Path, explicit=None) -> Path:
    if explicit:
        return Path(explicit)
    env = os.environ.get(f"DUPLEXDATAPREP_{corpus.upper()}_CONFIG")
    if env:
        return Path(env)
    config_dir = os.environ.get("DUPLEXDATAPREP_CONFIG_DIR")
    if config_dir and (Path(config_dir) / f"{corpus}.yaml").exists():
        return Path(config_dir) / f"{corpus}.yaml"
    return Path(package_dir) / f"{corpus}.yaml"


def load_config(corpus: str, package_dir: Path, explicit=None,
                overrides: dict | None = None) -> dict:
    path = config_path(corpus, package_dir, explicit)
    if not path.exists():
        raise FileNotFoundError(f"no config for corpus {corpus!r} at {path}")
    cfg = _load_extending(path)
    if overrides:
        cfg = deep_update(cfg, overrides)
    cfg["_config_path"] = str(path)
    return cfg
