"""CANDOR -> speaker channels.

CANDOR ships one 48 kHz *stereo* mp3 per conversation, channel 0 / channel 1
carrying one speaker each. `duplexdataprep extract candor` splits it into two 16 kHz
mono FLACs up front so MFA gets exact seeks and no crosstalk; this adapter then
writes a single-tier TextGrid per side.

    audio/candor/<cid>-ch0.flac
    corpus/candor/shardNNN/<cid>-ch0.flac      -> ../../../audio/candor/...
    corpus/candor/shardNNN/<cid>-ch0.TextGrid  tier "<user_id>"

On ABCI the release is only `Candor.tar`, so a second route exists:
`extract candor --from-tar` writes the duplex layout (`layout_root:`) and
`manifest candor` builds utterance manifests from the AWS word times, as for
OpenYAP; `audio.mode: manifest` then takes each side's audio from them.
File ids stay `<cid>-ch0` / `-ch1` either way.

Turns longer than `resegment.max_dur` are cut at their widest inter-word pauses;
CANDOR's turn tables otherwise contain aggregated backchannel runs up to ~52
minutes long, which forced alignment cannot handle.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from types import SimpleNamespace

from ...core.manifests import channels_of, load_jsonl
from ...core.segments import is_alignable, resegment_on_words
from ..base import Channel, ChannelSource, lhotse_words, register


@register
class Candor(ChannelSource):
    name = "candor"

    def configure(self) -> None:
        m = self.config["manifests"]
        root = Path(m["root"])
        self.variant = self.config.get("variant", "audiophile")
        self.recordings_path = root / m["recordings"]
        self.supervisions_path = root / m["supervisions"].format(variant=self.variant)

        audio = self.config["audio"]
        self.audio_mode = audio.get("mode", "extracted")    # extracted | manifest
        if self.audio_mode not in ("extracted", "manifest"):
            raise ValueError(f"audio.mode must be extracted|manifest, not {self.audio_mode!r}")
        self.audio_dir = Path(audio["dir"]) if audio.get("dir") else None
        self.audio_ext = audio.get("ext", ".flac")
        lr = self.config.get("layout_root")
        self.layout_root = Path(lr) if lr else None

        reseg = self.config.get("resegment", {})
        self.max_dur = float(reseg.get("max_dur", 20.0))
        self.min_gap = float(reseg.get("min_gap", 0.30))

    # ---------------------------------------------------------------- text

    def normalize(self, text: str) -> str:
        """CANDOR transcript -> MFA-friendly text.

        CANDOR is cased and punctuated ASR output. MFA's own cleanup handles
        both, so this mostly guards against empty/whitespace-only turns.
        """
        return " ".join(text.split())

    # ------------------------------------------------------------ channels

    def iter_channels(self, limit: int = 0):
        recs = {}
        for i, r in enumerate(load_jsonl(self.recordings_path)):
            if limit and len(recs) >= limit:
                break
            recs[r["id"]] = {"duration": r["duration"], "index": i,
                             "channels": channels_of(r)}
        print(f"[candor] {len(recs)} recordings", flush=True)

        turns: dict[tuple, list] = defaultdict(list)
        words_of: dict[tuple, list] = defaultdict(list)
        speakers: dict[tuple, str] = {}
        n_sup = n_dropped = n_split = n_split_out = 0
        for s in load_jsonl(self.supervisions_path):
            rid = s["recording_id"]
            if rid not in recs:
                continue
            n_sup += 1
            key = (rid, s["channel"])
            speakers.setdefault(key, str(s.get("speaker") or f"{rid}_{s['channel']}"))

            words = (s.get("alignment") or {}).get("word") or []
            words_of[key].extend(lhotse_words(s))
            pieces = resegment_on_words(s["start"], s["duration"], words,
                                        max_dur=self.max_dur, min_gap=self.min_gap)
            if len(pieces) > 1:
                n_split += 1
                n_split_out += len(pieces)

            for start, end, sub_text in pieces:
                text = self.normalize(sub_text if sub_text is not None else s["text"])
                if not is_alignable(text):
                    n_dropped += 1
                    continue
                turns[key].append((start, end, text))

        print(f"[candor] {n_sup} supervisions -> {sum(len(v) for v in turns.values())} "
              f"utterances ({n_split} split into {n_split_out}, "
              f"{n_dropped} dropped as non-lexical)", flush=True)

        self.stats = {
            "variant": self.variant,
            "recordings": len(recs),
            "supervisions": n_sup,
            "resegmented_supervisions": n_split,
            "resegmented_into": n_split_out,
            "dropped_non_lexical": n_dropped,
        }

        for rid, rec in recs.items():
            for ch in (0, 1):
                key = (rid, ch)
                if key not in turns:
                    continue
                if self.audio_mode == "manifest":
                    audio = Path(rec["channels"][ch])
                else:
                    audio = self.audio_dir / f"{rid}-ch{ch}{self.audio_ext}"
                yield Channel(
                    file_id=f"{rid}-ch{ch}",
                    audio_path=audio,
                    speaker=speakers[key],
                    duration=rec["duration"],
                    turns=turns[key],
                    group=rid,
                    group_index=rec["index"],
                    words=sorted(words_of[key]) or None,
                )

    # ------------------------------------------------------- manifest stage

    def build_manifests(self, **kwargs) -> dict:
        """Layout route only: utterance manifests from the AWS word times of
        `extract candor --from-tar` output. The Delta route ships manifests."""
        if self.layout_root is None:
            return super().build_manifests(**kwargs)
        from ..duplex.manifest import build_manifests
        seg = self.config.get("segment", {})
        side_ch = {"a": 0, "b": 1}
        view = SimpleNamespace(
            name=self.name, root=self.layout_root, config=self.config,
            manifest_dir=self.recordings_path.parent,
            manifest_names={"recordings": self.recordings_path.name,
                            "supervisions": self.supervisions_path.name},
            segment_cfg={"pause_split": float(seg.get("pause_split", 1.0)),
                         "max_dur": float(seg.get("max_dur", 20.0)),
                         "min_gap": float(seg.get("min_gap", 0.30)),
                         "pad": float(seg.get("pad", 0.30)),
                         "word_types": tuple(seg.get("word_types", ["word"]))},
            keep_word_timing=True, restored_dir=None, restore_cfg={},
            file_id=lambda cid, side: f"{cid}-ch{side_ch[side]}")
        return build_manifests(view, **kwargs)

    def legacy_stream(self, conv: str, spk: str) -> str:
        return f"{conv}-ch{ {'a': 0, 'b': 1}[spk]}"

    # ------------------------------------------------------------- collect

    @property
    def supervisions(self) -> str:
        return str(self.supervisions_path)

    def stem_key(self, stem: str) -> tuple[str, int]:
        # <cid>-ch0 -> (<cid>, 0)
        rid, ch = stem.rsplit("-ch", 1)
        return rid, int(ch)
