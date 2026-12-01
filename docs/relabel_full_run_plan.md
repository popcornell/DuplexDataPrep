# Full run plan (2026-11-06)

All 1,602 conversations (3,204 speaker streams, ~2,000 stream-hours), using the pipeline settled on the pilot
(see README "Pilot results and decisions"). Resources kept small: **one GPU per decoding job, one CPU node
for CPU stages**, all on the reservation queue R9920261300.

## Size estimates (from the pilot: 3.41 h segment audio = 34% of 10 stream-hours)
| stage | resource | pilot speed | full run (~680 h segment audio) |
|---|---|---|---|
| 1. segmentation (VAD, 16 kHz copy) | 1 CPU node (32 workers) | — | ~1 h |
| 2. Nemotron verbatim (vLLM) | **1 GPU** (rt_HG) | 259x real time | ~3 h + startup |
| 3. Granite 2B | **1 GPU** (rt_HG) | 98x real time | ~7 h |
| 4. filter, split, MFA, finalize | 1 CPU node | MFA ~160x | ~5-6 h |

Stages 2 and 3 run at the same time after stage 1 (2 GPUs in total, never more). Stage 4 starts when both finish.

## Layout
- 16 shards of ~100 conversations: `configs/full/shard_XX.txt`; outputs in `outputs/full/shard_XX/`
  (same files as the pilot run directory). Every stage is resumable and skips finished shards.
- Storage: 16 kHz stream copies ~220 GB. File count kept low (group is at ~501M of 600M files):
  MFA gets **one wav + one TextGrid per stream** (pieces as TextGrid intervals) instead of one file per piece,
  so the whole run writes ~20k files instead of ~1.5M.

## Changes from the pilot
- Nemotron: only the `verbatim` prompt (nearmic dropped).
- Segmentation parallelized over streams.
- MFA input/output per stream (validated on the pilot against the per-piece run before stage 4).

## Jobs
`jobs/full_segment.sh` -> (`jobs/full_nemotron.sh`, `jobs/full_granite.sh`) -> `jobs/full_post.sh`,
chained with PBS dependencies. Final outputs: `outputs/full/shard_XX/final/` plus `outputs/full/summary.md`.
