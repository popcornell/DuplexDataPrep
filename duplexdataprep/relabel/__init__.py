"""Pseudo-labels for any speaker-channel corpus (ported from openyap-relabel).

Re-transcribe every speaker channel instead of trusting the release's labels,
keep only the text two systems agree on, and force-align it:

    streams    channels of the corpus -> <out>/shard_XX/streams.jsonl.gz
               (audio path, speaker, session, reference words) -- the only
               stage that needs the corpus adapter; the rest read this file
    segment    16 kHz copies (one per audio variant in use), Silero VAD + reference word spans -> <= 30 s segments
    nemotron   Nemotron 3.5 Transcribe, verbatim prompt (vLLM server, 1 GPU)
    granite    Granite Speech 5.0 2B (1 GPU), the cross-check
    filter     clean Nemotron text; trusted if loose WER <= 10 % vs Granite or
               vs the reference labels (the latter skipped where they contain
               the partner's words)
    split      cut segments at reference pauses >= 0.5 s; one wav + one
               TextGrid per stream for MFA
    mfa-prep / mfa-dict   OOV words -> G2P -> dictionary (the job runs `mfa`)
    finalize   MFA words/phones + per-segment flags (text, timing drift)
    summary / dnsmos-filter / export
               shard summary, stream-level DNSMOS filter (OVRL >= 2.75), and
               Lhotse recordings + supervisions for `duplexdataprep cuts`

Corpus-agnostic: anything that yields `Channel`s works. Reference words come
from `Channel.words` (ASR words, ground-truth word timing or an earlier
alignment); a channel with only turns gets one pseudo-word per token spanning
its turn, which still places segments and pauses but gives no timing check.
Audio is chosen per role by `relabel.audio` (segment, asr, mfa, dnsmos,
export; default `audio.use`), so raw and restored (Sidon) audio can be mixed,
and `relabel.stages` turns Granite, MFA and DNSMOS off (see config.py).
"""
