"""OpenYAP-1K -> speaker channels.

The Agentic Data Company duplex release: two mono 48 kHz FLACs per
conversation on one timeline, per-word ASR times, no turn table. It is the
reference duplex layout, so the adapter is `DuplexLayout` unchanged:

    duplexdataprep manifest openyap                          # word times -> manifests
    duplexdataprep restore  openyap --shard i --n-shards N   # optional: Sidon, 48 -> 24 kHz
    duplexdataprep relabel ...                               # pseudo-labels (README)

Speaker ids (`spk_<hex>`) are corpus-wide, so unlike NOTSOFAR nothing needs
scoping.
"""

from __future__ import annotations

from ..base import register
from ..duplex import DuplexLayout


@register
class OpenYap(DuplexLayout):
    name = "openyap"
