"""Duplex layout -> speaker channels (shared by OpenYAP-1K and SSSD).

A duplex release is one mono FLAC per speaker on a shared timeline, so each
side is already a speaker channel: no extraction, no separation. What it lacks
is a turn table, so `duplexdataprep manifest <corpus>` builds utterances from
the ASR word times first (see `manifest.py` for the layout).

    duplexdataprep manifest <corpus>                         # word times -> manifests
    duplexdataprep restore  <corpus> --shard i --n-shards N  # optional: Sidon (GPU)
    duplexdataprep relabel ...                               # pseudo-labels (README)

    <root>/<cid>/speaker_a.flac      file_id <cid>-a, channel 0
    <root>/<cid>/speaker_b.flac      file_id <cid>-b, channel 1

Subclasses only set `name`; everything else comes from the YAML.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from ...core.manifests import load_jsonl
from ...core.segments import is_alignable
from ..base import Channel, ChannelSource, lhotse_words

SIDE_OF_CHANNEL = {0: "a", 1: "b"}
CHANNEL_OF_SIDE = {v: k for k, v in SIDE_OF_CHANNEL.items()}


class DuplexLayout(ChannelSource):
    name = "duplex"

    def configure(self) -> None:
        cfg = self.config
        self.root = Path(cfg["root"])
        m = cfg["manifests"]
        self.manifest_dir = Path(m["dir"])
        self.manifest_names = {
            "recordings": m["recordings"],
            "recordings_restored": m.get("recordings_restored",
                                         f"{self.name}_recordings_restored.jsonl.gz"),
            "supervisions": m["supervisions"],
        }
        self.recordings_path = self.manifest_dir / m["recordings"]
        self.supervisions_path = self.manifest_dir / m["supervisions"]

        seg = cfg.get("segment", {})
        self.segment_cfg = {
            "pause_split": float(seg.get("pause_split", 1.0)),
            "max_dur": float(seg.get("max_dur", 20.0)),
            "min_gap": float(seg.get("min_gap", 0.30)),
            "pad": float(seg.get("pad", 0.30)),
            # transcript token types that become words; [word, filler] keeps
            # filler-only stretches ("um") as speech for relabel segmentation
            "word_types": tuple(seg.get("word_types", ["word"])),
        }
        self.keep_word_timing = bool(cfg.get("keep_word_timing", True))
        self.restore_cfg = cfg.get("restore") or {}

    # ---------------------------------------------------------------- paths

    def file_id(self, cid: str, side: str) -> str:
        return f"{cid}-{side}"

    def raw_path(self, cid: str, side: str) -> Path:
        return self.root / cid / f"speaker_{side}.flac"

    # ---------------------------------------------------------------- text

    def normalize(self, text: str) -> str:
        """Cased, punctuated ASR words; MFA's own cleanup handles both."""
        return " ".join(text.split())

    # ------------------------------------------------------- manifest stage

    def build_manifests(self, **kwargs) -> dict:
        from .manifest import build_manifests
        return build_manifests(self, **kwargs)

    # ------------------------------------------------------------ channels

    def iter_channels(self, limit: int = 0):
        if not self.recordings_path.exists():
            raise FileNotFoundError(
                f"{self.recordings_path} not found -- run "
                f"`duplexdataprep manifest {self.name}` first")

        recs = {}
        for i, r in enumerate(load_jsonl(self.recordings_path)):
            if limit and len(recs) >= limit:
                break
            recs[r["id"]] = {"duration": r["duration"], "index": i}
        print(f"[{self.name}] {len(recs)} conversations", flush=True)

        turns: dict[tuple, list] = defaultdict(list)
        words: dict[tuple, list] = defaultdict(list)
        speakers: dict[tuple, str] = {}
        n_sup = n_dropped = 0
        for s in load_jsonl(self.supervisions_path):
            rid = s["recording_id"]
            if rid not in recs:
                continue
            n_sup += 1
            key = (rid, s["channel"])
            words[key].extend(lhotse_words(s))
            text = self.normalize(s["text"])
            if not is_alignable(text):
                n_dropped += 1
                continue
            turns[key].append((s["start"], s["start"] + s["duration"], text))
            speakers.setdefault(key, str(s.get("speaker") or f"{rid}_{s['channel']}"))

        self.stats = {
            "recordings": len(recs),
            "supervisions": n_sup,
            "dropped_non_lexical": n_dropped,
        }

        for rid, rec in recs.items():
            for ch, side in SIDE_OF_CHANNEL.items():
                key = (rid, ch)
                if key not in turns:
                    continue
                yield Channel(
                    file_id=self.file_id(rid, side),
                    audio_path=self.raw_path(rid, side),
                    speaker=speakers[key],
                    duration=rec["duration"],
                    turns=turns[key],
                    group=rid,
                    group_index=rec["index"],
                    words=sorted(words[key]) or None,
                )

    # ------------------------------------------------------------- collect

    @property
    def supervisions(self) -> str:
        return str(self.supervisions_path)

    def stem_key(self, stem: str) -> tuple[str, int]:
        # <cid>-a -> (<cid>, 0)
        rid, side = stem.rsplit("-", 1)
        return rid, CHANNEL_OF_SIDE[side]
