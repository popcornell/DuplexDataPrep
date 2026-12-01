"""SSSD -> speaker channels.

The release is one 16 kHz *stereo* FLAC per conversation (one speaker per
channel) with Parakeet-v3 word times in a Lhotse supervision manifest.
`duplexdataprep extract sssd` splits it once into the duplex layout (one mono
FLAC + one transcript JSON per side); from there it is `DuplexLayout`:

    duplexdataprep extract  sssd               # stereo -> <layout>/<rec>/speaker_{a,b}.flac
    duplexdataprep manifest sssd               # word times -> manifests
    duplexdataprep restore  sssd ...           # optional: Sidon
    duplexdataprep relabel ...                 # pseudo-labels (README)

Channel 0 -> side a, channel 1 -> side b.
"""

from __future__ import annotations

from ..base import register
from ..duplex import DuplexLayout


@register
class Sssd(DuplexLayout):
    name = "sssd"
