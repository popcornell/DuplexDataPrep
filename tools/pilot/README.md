# Relabel pilot scripts (frozen)

The analysis scripts behind the relabel pilot decisions (2026-11-06 .. 11-09),
copied unchanged from `openyap-relabel` at commit `5d31d84`. They are a record
of the evidence, not a maintained part of the package:

| script | what it showed |
|---|---|
| `select_pilot.py` | the 5 pilot conversations across crosstalk levels (`pilot_conversations.txt`) |
| `agreement.py` | Nemotron vs Granite vs provided WER; the `nearmic` prompt deletes the speaker's own speech |
| `bleed_check.py`, `bleed_validate.py` | no audible partner bleed in 201 streams (detector validated by injection) |
| `make_mfa_corpus.py`, `mfa_report.py`, `compare_alignments.py` | MFA on provided text gives the same timings as on Nemotron text |
| `split_report.py` | splitting at pauses >= 0.5 s: drifting segments 4.8 % -> 2.1 % of audio |
| `timing_bias.py`, `stream_drift.py` | the ~45 ms provided-vs-MFA offset, accepted without correction |
| `spotcheck.py` | Praat spot-check export (MFA vs provided word boundaries) |

They use the old run layout (`outputs/<run>/`, rows keyed conv/spk, `OY_DATA`/`OY_OUT`)
and import `common.py`/`agreement.py` from this directory. `jobs/pilot.sh`,
`jobs/mfa_pilot.sh` and `jobs/mfa_split.sh` also call the old pipeline scripts
(`segment.py`, `run_nemotron.py`, ...), which now live in `duplexdataprep.relabel`;
to re-run the pilot exactly, check out `openyap-relabel` at `5d31d84`.
