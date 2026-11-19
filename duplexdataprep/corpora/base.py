"""The one interface every corpus implements.

A corpus, for this pipeline's purposes, is a stream of **single-speaker
channels**: one mono audio file, one speaker, and that speaker's turns in
absolute recording time. Fisher is two conversation sides, CANDOR is a stereo
mp3 split in two, NOTSOFAR-1 is the close-talk mic per participant. Everything
downstream -- TextGrid writing, sharding, alignment, folding alignments back,
cut construction, FastMSS simulation -- is corpus-agnostic once a corpus can be
expressed this way.

Note "speaker channel", not "recording channel". A far-field array channel is
not a ChannelSource: it carries every speaker at once and cannot be force
aligned without separation first.
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from ..core.config import load_config


@dataclass
class Channel:
    """One speaker's channel, ready to be written as an MFA corpus file."""

    file_id: str
    """MFA file stem, e.g. `fe_03_00001-A`. Identifies the file everywhere
    downstream: TextGrid name, quality tables, blocklists."""

    audio_path: Path
    """Existing mono audio. Adapters that must cut or decode audio (CANDOR's
    stereo split) do so before yielding, so this always points at a real file."""

    speaker: str
    """TextGrid tier name -- MFA reads the tier name as the speaker id."""

    duration: float
    """Recording duration; becomes the TextGrid `xmax`."""

    turns: list[tuple[float, float, str]]
    """(start, end, normalized_text) in absolute recording time."""

    group: str
    """Recording id. Channels sharing a group land in the same shard."""

    group_index: int
    """Ordinal of the recording in the source manifest; drives round-robin
    sharding, so both sides of a conversation stay together."""

    words: list[tuple[float, float, str]] | None = field(default=None, repr=False)
    """Reference word times (start, end, word) in absolute recording time, when
    the release has them (ASR words, ground-truth word timing, or an earlier
    alignment). `relabel` uses them to place segments, cut at pauses, check
    timing drift and find speech for DNSMOS; None means turns only."""

    session: str | None = None
    """Conversation the channel belongs to, when that is wider than `group`
    (NOTSOFAR: one recording per close-talk mic, several per meeting). The
    relabel partner check compares channels of one session. None = `group`."""

    @property
    def conversation(self) -> str:
        return self.session or self.group


def lhotse_words(sup: dict) -> list[tuple[float, float, str]]:
    """A supervision's `alignment.word` ([symbol, start, duration, ...]) ->
    [(start, end, symbol)] in absolute time."""
    out = []
    for w in (sup.get("alignment") or {}).get("word") or []:
        s, d = float(w[1]), float(w[2])
        out.append((round(s, 3), round(s + d, 3), str(w[0])))
    return out


class ChannelSource(ABC):
    """Adapter protocol: turn a corpus into a stream of speaker channels.

    Paths and parameters come from the corpus's YAML config (see
    `duplexdataprep.core.config`); only behaviour lives in the subclass.
    """

    name: str

    def __init__(self, config=None, **overrides) -> None:
        pkg_dir = Path(inspect.getfile(type(self))).resolve().parent
        self.config = load_config(self.name, pkg_dir, explicit=config,
                                  overrides=overrides or None)
        self.stats: dict = {}
        self._configure_audio()
        self.configure()

    def _configure_audio(self) -> None:
        """`audio.use` (raw | restored) and where restored audio lives. Shared
        by every corpus, so any of them can be Sidon-restored and then
        aligned, relabelled or scored on the restored files."""
        audio = self.config.get("audio") or {}
        self.audio_use = audio.get("use", "raw")
        if self.audio_use not in ("raw", "restored"):
            raise ValueError(f"audio.use must be raw|restored, not {self.audio_use!r}")
        rd = audio.get("restored_dir")
        self.restored_dir = Path(rd) if rd else None
        self.restored_ext = audio.get("restored_ext", ".flac")

    def configure(self) -> None:
        """Hook: derive attributes from `self.config` after it is loaded."""

    @abstractmethod
    def iter_channels(self, limit: int = 0) -> Iterator[Channel]:
        """Yield every speaker channel with its *raw* audio path. `limit` caps
        *recordings*, not channels. Stages call `channels()`, which applies
        `audio.use`.

        Implementations should record `recordings`, `supervisions` and
        `dropped_non_lexical` in `self.stats` as they go.
        """

    def channels(self, limit: int = 0, audio: str | None = None) -> Iterator[Channel]:
        """`iter_channels` with the audio variant applied: `audio` (raw |
        restored) overrides `audio.use`. Restored audio is sample-exact
        against the raw file, so turns and word times carry over unchanged."""
        use = audio or self.audio_use
        if use not in ("raw", "restored"):
            raise ValueError(f"audio must be raw|restored, not {use!r}")
        for ch in self.iter_channels(limit=limit):
            if use == "restored":
                ch.audio_path = self.restored_path(ch.file_id)
            yield ch

    def restored_path(self, file_id: str) -> Path:
        if self.restored_dir is None:
            raise ValueError(f"{self.name}: audio.restored_dir is not set in "
                             f"{self.config.get('_config_path')}")
        return self.restored_dir / f"{file_id}{self.restored_ext}"

    @abstractmethod
    def normalize(self, text: str) -> str:
        """Transcript convention -> aligner-friendly text."""

    def build_manifests(self, **kwargs) -> dict:
        """Raw release tree -> Lhotse-style manifests.

        Only for corpora whose release ships none, like NOTSOFAR-1. Fisher
        and CANDOR already have theirs, so the default refuses.
        """
        raise NotImplementedError(
            f"{self.name} already ships Lhotse manifests; `duplexdataprep manifest` is "
            "only for corpora whose release has none")

    def restore_items(self, limit: int = 0):
        """(Channel, source audio, restored destination) for `duplexdataprep restore`.

        Any corpus with a `restore:` config section and `audio.restored_dir`
        can be restored; the Channel's `turns` are what the optional
        post-restoration gate keeps.
        """
        if not self.config.get("restore"):
            raise NotImplementedError(
                f"{self.name}: no `restore:` section in {self.config.get('_config_path')}")
        for ch in self.channels(limit=limit, audio="raw"):
            yield ch, ch.audio_path, self.restored_path(ch.file_id)

    def legacy_stream(self, conv: str, spk: str) -> str:
        """Stream id (= `file_id`) of a row from the standalone
        openyap-relabel runs, which keyed streams as (conv, spk in a|b)."""
        return f"{conv}-{spk}"

    # ---- used when folding alignments back (core.collect)

    @property
    @abstractmethod
    def supervisions(self) -> str:
        """Path to the source supervision manifest the alignments attach to."""

    @abstractmethod
    def stem_key(self, stem: str) -> tuple[str, int]:
        """TextGrid stem -> (recording_id, channel). Inverse of `file_id`."""


# ------------------------------------------------------------------ registry

_REGISTRY: dict[str, type[ChannelSource]] = {}


def register(cls: type[ChannelSource]) -> type[ChannelSource]:
    _REGISTRY[cls.name] = cls
    return cls


def get_source(name: str, config=None, **overrides) -> ChannelSource:
    if name not in _REGISTRY:
        raise KeyError(f"unknown corpus {name!r}; have {sorted(_REGISTRY)}")
    return _REGISTRY[name](config=config, **overrides)


def available() -> list[str]:
    return sorted(_REGISTRY)
