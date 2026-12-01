# DuplexDataPrep

Multi-speaker corpus preprocessing for forced alignment and FastMSS meeting
simulation. Extracted from the MFA repo so the same pipeline can run over any
corpus that can be expressed as *single-speaker channels*: Fisher, CANDOR,
SSSD, NOTSOFAR-1 and duplex releases like OpenYAP-1K.

There are two ways to get word alignments for a corpus:

- **relabel** (`duplexdataprep relabel`, the default for OpenYAP, SSSD and
  CANDOR, and usable on any corpus): each speaker channel is transcribed again
  with Nemotron 3.5 Transcribe, cross checked against Granite Speech 5.0 and the
  release's own labels, cut at pauses and force aligned with MFA. Segments and
  streams that fail a check are flagged instead of aligned. Ported from the
  standalone `openyap-relabel` project; see [Pseudo labels](#pseudo-labels-relabel).
- **prep/collect**: the release's own turns go to MFA unchanged and the
  alignments are folded back into its supervisions. Kept for Fisher and
  NOTSOFAR parity with the Delta pipeline.

Either way the chain around it is the same: optional **Sidon** restoration
(any corpus) → labels → **DNSMOS** per channel → Lhotse CutSets → FastMSS
simulated meetings.

FastMSS itself stays an unmodified external dependency. This package is the
pre/post work around it.

## Layout

```
duplexdataprep/
  core/                 corpus-agnostic stages
    manifests.py  segments.py  textgrid.py  sharding.py
    config.py     prep.py      collect.py
    restore.py    Sidon speech restoration (GPU), any corpus with a `restore:` section
    dnsmos.py     DNSMOS P.835 per speaker channel, speech only (CPU)
    cuts.py       supervisions -> FastMSS-ready Lhotse CutSets
  relabel/              pseudo labels for any corpus (see below)
    streams.py segment.py asr.py text.py filter.py split.py mfa.py finalize.py
    report.py  export.py  omniio.py
  corpora/              one directory per corpus
    base.py             Channel, ChannelSource, the registry
    duplex/             the duplex layout (one FLAC + word JSON per side), shared adapter
      manifest.py       ASR word times -> utterances + manifests
    openyap/            DuplexLayout as is
    sssd/               DuplexLayout + extract.py (stereo FLAC -> duplex layout)
    candor/             turn tables (Delta) or the duplex layout (ABCI)
      extract.py        stereo mp3 -> per-speaker 16 kHz FLAC (Delta)
      from_tar.py       Candor.tar -> duplex layout (ABCI)
    fisher/             + from_cuts.py (ABCI: MFA cut manifest + Sidon audio -> manifests)
    notsofar/           close-talk track only; + manifest.py (raw release tree -> manifests)
configs/
  abci/<corpus>.yaml    ABCI paths for every corpus (packaged YAMLs are Delta paths)
  abci/sidon/           the same with `audio.use: restored`
  abci/legacy/          the finished standalone relabel runs, read only
  shards/<corpus>/      shard lists of those runs
jobs/abci/              PBS jobs: prepare, restore, dnsmos, relabel_*, omniio, submit_relabel.sh
tools/                  parity_prep.sh  parity_collect.sh  parity_relabel.sh
                        smoke_notsofar.sh  make_notsofar_fixture.py
                        restore_dnsmos.sbatch  align_collect.sbatch   (Delta)
                        pilot/   frozen scripts behind the relabel pilot decisions
docs/                   relabel full run plan, saved model cards
```
## The one abstraction

```python
@dataclass
class Channel:
    file_id: str      # MFA file stem, e.g. fe_03_00001-A
    audio_path: Path  # existing mono audio (symlinked into the shard)
    speaker: str      # TextGrid tier name == speaker id
    duration: float   # recording duration -> TextGrid xmax
    turns: list[tuple[float, float, str]]   # (start, end, normalized text)
    group: str        # recording id; channels of one recording share a shard
    group_index: int  # recording ordinal -> round-robin shard
    words: list[tuple[float, float, str]] | None  # reference word times, if the release has them
    session: str | None  # conversation, when wider than `group` (NOTSOFAR meetings)
```

`words` come from the supervisions' `alignment.word`: ASR words (OpenYAP,
SSSD, CANDOR), ground truth word timing (NOTSOFAR) or an earlier MFA
alignment (Fisher on ABCI). Stages call `source.channels(audio=...)`, which
swaps in the Sidon output under `audio.restored_dir` when `audio.use` (or the
`audio` argument) is `restored`. Restored audio is sample exact against the
raw file, so turns and word times carry over unchanged.

A corpus adapter yields these and supplies three small rules: `normalize(text)`,
`supervisions` (the manifest alignments attach back to), and `stem_key(stem) ->
(recording_id, channel)`. Config arrives as `self.config`; `configure()` is the
hook that turns it into attributes.

**"Speaker channel", not "recording channel."** A far-field array channel is not
a `ChannelSource`: it carries every speaker at once and cannot be force aligned
without separation first. For NOTSOFAR-1 that means the close-talk track is the
pipeline input; the far-field mixture is an evaluation target, not a source.

## Config

Paths and parameters live in `corpora/<name>/<name>.yaml`, never in code.
Resolution order, first hit wins:

1. `--config /path/to.yaml`
2. `$DUPLEXDATAPREP_<CORPUS>_CONFIG` — e.g. `DUPLEXDATAPREP_CANDOR_CONFIG`
3. `$DUPLEXDATAPREP_CONFIG_DIR/<corpus>.yaml` — a whole directory of overrides
4. the packaged default

Every string is passed through `expandvars`/`expanduser`, so a config can be
written against `$MY_DATA_ROOT` and moved between machines unedited. Keys a
config omits fall back to the adapter's defaults, so an override file only needs
the lines it changes.

```bash
duplexdataprep config candor                       # print the resolved config
duplexdataprep config candor --config mine.yaml
```

A config can start from another with `extends: <path>` (relative to the file),
and then lists only what it changes. `configs/abci/sidon/*.yaml` and
`configs/abci/legacy/*.yaml` are built this way on top of `configs/abci/*.yaml`.
On ABCI the job scripts set `DUPLEXDATAPREP_CONFIG_DIR=configs/abci`.

CANDOR's `variant` (`audiophile` | `cliffhanger` | `backbiter`) is substituted
into the supervisions filename, so switching turn tables is a one-line edit.

## Use

```bash
# CANDOR only: split stereo mp3 -> per-speaker 16 kHz FLAC (SLURM array friendly)
duplexdataprep extract candor --shard 0 --n-shards 8 --jobs 8

# NOTSOFAR only: raw release tree -> manifests (it ships none)
duplexdataprep manifest notsofar --split dev_set

# build a sharded MFA corpus (audio symlinked, one TextGrid per speaker channel)
duplexdataprep prep fisher   --corpus-dir corpus/fisher    # n_shards from the config
duplexdataprep prep candor   --corpus-dir corpus/candor
duplexdataprep prep notsofar --corpus-dir corpus/notsofar

# ... run MFA over corpus/<ds>/shardNNN ...

# fold the aligned TextGrids back into supervisions
duplexdataprep collect fisher --aligned-dir out/fisher \
    --output out/manifests/fisher_supervisions_mfa.jsonl.gz --phones
```

The duplex chain, end to end (OpenYAP-1K):

```bash
duplexdataprep manifest openyap                              # word times -> utterances
sbatch --array=0-39 --export=ALL,CORPUS=openyap,N_SHARDS=40 tools/restore_dnsmos.sbatch
duplexdataprep prep openyap --corpus-dir corpus/openyap
sbatch --array=0-39 --export=ALL,CORPUS=openyap tools/align_collect.sbatch
duplexdataprep cuts openyap --supervisions logs/openyap/supervisions_mfa_shard*.jsonl.gz \
    --recordings out/manifests/openyap_recordings_sidon24k.jsonl.gz \
    --resample 16000 --out-dir out/manifests [--blocklist bad_channels.json]
# -> FastMSS: prep_meeting_source.py + recipes/sim.py on <prefix>_cuts_mfa_utt.jsonl.gz
```

Without an install, `PYTHONPATH=<this dir> python3 -m duplexdataprep ...` works the same.

Each stage has its own dependencies, and on Delta they live in different envs, so
nothing is installed together: `restore` needs torch/torchaudio (`sidon` env),
`dnsmos` needs onnxruntime + scipy + soundfile (urgent_baselines env), `cuts`
needs lhotse (`fastmss` env). All of them need PyYAML.

`prep` and `extract` need only PyYAML; `collect` also needs `praatio`, imported
lazily so corpus construction never pays for it. On Delta both are in the `mfa`
conda env.

## Pseudo labels (relabel)

Ported from `openyap-relabel` (pilot and full runs, 2026-11-06 to 11-09). The
stages are corpus agnostic: `relabel streams` is the only one that calls the
corpus adapter, and it writes one table per shard
(`<relabel.out>/shard_XX/streams.jsonl.gz`: audio path, speaker, session,
reference words). Every later stage reads that table.

| step | what it does | env on ABCI | resource |
|---|---|---|---|
| `streams` | channels → stream tables; shards keep whole sessions together | data | login or CPU |
| `segment` | 16 kHz copies, Silero VAD ∪ reference word spans, segments ≤ 30 s | granite | 1 rt_HC |
| `nemotron` | Nemotron 3.5 Transcribe, verbatim prompt, local vLLM server | nemo-speech | 1 GPU |
| `granite` | Granite Speech 5.0 2B, the cross check (optional) | granite | 1 GPU |
| `filter` | cleaned Nemotron text; trusted if loose WER ≤ 10 % vs Granite or vs the reference | granite | CPU |
| `split` | cut at reference pauses ≥ 0.5 s; one wav + one TextGrid per stream (optional, with MFA) | mfa | CPU |
| `mfa-prep`, `mfa-dict` | OOVs → `mfa g2p` → dictionary (the job runs `mfa`) | mfa | CPU |
| `finalize` | MFA words/phones, timing flag (median drift > 200 ms) | mfa | CPU |
| `summary`, `dnsmos-filter`, `export` | run summary, stream filter (OVRL ≥ 2.75), Lhotse manifests | data | CPU |
| `omniio` | OMNIIO archive of the streams (and optionally clips) + segment/stream tables | absynth | CPU |

Decisions from the pilot (5 conversations, 1,492 segments, 3.4 h), kept as defaults:

- The text for MFA is the cleaned Nemotron verbatim output. Tags (`<spk:N>`,
  `<sty:...>`, `<ev:...>`) are removed, as are laughter and cut off words
  with a trailing hyphen. A `<spk:N>` tag flags the segment. The `nearmic`
  prompt was dropped because it deleted the speaker's own speech.
- The reference labels lose their vote on a stream when more than 20 % of
  their words also occur in a partner stream of the same session within 1 s.
  This was the case for about 3 % of OpenYAP conversations. No audible partner
  bleed was found in 201 streams.
- MFA on the reference text gives the same timings as on the Nemotron text
  (86 % of segments within 50 ms).
- Splitting at pauses of 0.5 s or more reduced the share of audio in drifting
  segments from 4.8 % to 2.1 %. The ~45 ms reference vs MFA offset is not
  corrected.
- DNSMOS is computed on speech only: reference word regions merged across
  gaps < 0.5 s, regions ≥ 2 s, median over 9.01 s windows. Whole streams with
  OVRL < 2.75 are dropped. This protocol replaced the 12 × 10 s window protocol
  in `core.dnsmos`.

### Choosing audio and stages per run

Every input is assumed to be one speaker per channel already (duplex,
telephone, close talk), so there is no separation stage. Two `relabel:` keys
make the rest modular:

```yaml
relabel:
  audio: raw                  # one variant for every stage, or per role:
  # audio: {segment: raw, asr: raw, mfa: restored, dnsmos: raw, export: restored}
  stages: {granite: true, mfa: true, dnsmos: true}
```

| role | what reads it |
|---|---|
| `segment` | Silero VAD |
| `asr` | Nemotron and Granite |
| `mfa` | `split` and MFA |
| `dnsmos` | `duplexdataprep dnsmos` (original rate) |
| `export` | Lhotse recordings (original rate) and the OMNIIO streams/clips |

Roles left out take `audio.use`. Sidon output is sample exact against the raw
file, so segment and word times are shared by all variants. `segment` writes
one 16 kHz copy per variant in use (`shard_XX/audio16k_<variant>/`), so a
mixed run doubles that storage. `streams` refuses to start if a restored file
is missing (run `restore` first). Transcripts record their variant, and
resuming them with another `asr` variant is refused.

| stage off | effect |
|---|---|
| `granite: false` | no Granite job; the filter votes with the reference labels only (with no timed reference, segments over 2 words become `flag_no_vote`) |
| `mfa: false` | no split, G2P or MFA; `final` is `ok` for trusted text, `words` empty, `drift_ms` null |
| `dnsmos: false` | no DNSMOS job and no `dnsmos-filter`; `export` keeps every stream, OMNIIO `keep` is null |

`relabel plan <corpus>` prints the resolved choice, and `submit_relabel.sh`
and `relabel_post.sh` follow it. Runs made before this change (one variant,
`shard_XX/audio16k/`) are still read as they are; per-stage audio on them
needs `relabel streams --overwrite` and a new `segment`.

A corpus without word times still works. Each token of a turn then spans the
whole turn, which places segments and pauses between turns, and `drift_ms` is
left empty for those streams.

### Run on ABCI

```bash
jobs/abci/submit_relabel.sh openyap                 # prepare -> segment (+ dnsmos) -> nemotron + granite -> post -> omniio
jobs/abci/submit_relabel.sh candor --from segment   # stream tables already written
EXTRACT=1 jobs/abci/submit_relabel.sh sssd          # also rebuild the duplex layout from the release
jobs/abci/submit_relabel.sh openyap --restored      # configs/abci/sidon: relabel the Sidon output
```

`prepare.sh` ingests the corpus and writes the stream tables. The ingestion
step depends on the corpus:

| corpus | ABCI source | ingestion |
|---|---|---|
| openyap | `datasets/OpenYAP/open-yap-1k_2026-11-05_flac_9be1f11b` | `manifest openyap` |
| sssd | `datasets/SSSD` (16 kHz stereo + Parakeet words) | `extract sssd` → duplex layout, `manifest sssd` |
| candor | `datasets/Candor/Candor.tar` | `extract candor --from-tar` → duplex layout, `manifest candor` |
| fisher | `datasets/fisher` (Sidon 24 kHz sides + the Delta MFA cuts) | `manifest fisher` (`from_cuts.py`) |
| notsofar | `datasets/NOTSOFAR1/benchmark-datasets` | `manifest notsofar` (split from the config) |

The duplex layouts of SSSD and CANDOR written by the standalone run
(`relabel/{sssd,candor}/data`) have the same format, so `extract` is skipped
unless `EXTRACT=1`. The job writes outputs to `relabel.out`
(`/groups/gai51740/aci19134xt/relabel/<corpus>/raw`, or `.../sidon` for
restored audio). Per shard it writes `segments.jsonl`, `hyp_*.jsonl`,
`filtered.jsonl`, `mfa/` and `final/{segments.jsonl, textgrids/, summary.md}`.
For the whole run it writes `summary.md`, `dnsmos_speech_streams.csv`,
`dnsmos_filter.{tsv,md}` and `<corpus>_relabel_{recordings,supervisions}.jsonl.gz`.
The export feeds `cuts`:

```bash
duplexdataprep cuts openyap --recordings <out>/openyap_relabel_recordings.jsonl.gz \
    --supervisions <out>/openyap_relabel_supervisions.jsonl.gz --resample 16000 --out-dir <dir>
```

### OMNIIO archive

`relabel omniio` (`jobs/abci/omniio.sh`, chained after `post`) writes the
labelled corpus in the group's OMNIIO format (`omniio==0.1.2`, 16 bit FLAC at
16 kHz) to `relabel.omniio_dir`:

| path | content |
|---|---|
| `streams/` (`blob_*.bin`, `metadata.parquet`) | one item per speaker stream, id = stream id: the 16 kHz copy the labels were made on |
| `clips/` (with `--clips` / `CLIPS=1`) | one item per segment with `final == ok` on a kept stream, id = segment id |
| `segments.parquet` | every segment: stream, session, speaker, recording_id, channel, start, end, final, text_status, drift_ms, text, words `[{start, end, word}]`, stream_keep, in_clips |
| `streams.parquet` | every stream: session, speaker, recording_id, channel, duration, DNSMOS SIG/BAK/OVRL, keep, segment and ok hours |
| `README.json` | corpus, config, run directory, audio variant, thresholds, commit |

Segment times are seconds in the stream, so a duplex loader reads a span of a
`streams/` item with `omniio.interface.audio_read(path, start_byte, size,
start_time, end_time)`. The archives go under
`/groups/gai51740/aci19134xt/omniio/audio/<corpus>/relabel_<audio>`, not the
shared `AUD/corpora/OMNIIO`, because Fisher is LDC data and the licences of
the others have not been checked for sharing. Share them with `setfacl`. A
rerun appends only the ids that are not yet in an archive.

### The finished standalone runs

`configs/abci/legacy/{openyap,sssd,candor}.yaml` point at the outputs of the
2026-11 runs. Their rows are keyed (conv, spk), and each adapter's
`legacy_stream` maps them to stream ids, so `summary`, `dnsmos-filter` and
`export` read them without a rerun, and so does `omniio` (their 16 kHz copies
are `audio16k/<conv>_<spk>.wav`). The other stages refuse them. Export needs
the corpus manifests (`duplexdataprep manifest <corpus>`).

| corpus | segment audio | ok | ok hours in streams with OVRL ≥ 2.75 |
|---|---|---|---|
| OpenYAP, 3,204 streams | 1,120.6 h | 917.4 h (81.9 %) | 862.4 h |
| SSSD, 3,174 streams | 782.9 h | 650.6 h (83.1 %) | 537.5 h |
| CANDOR, 3,312 streams | 1,093.2 h | 787.3 h (72.0 %) | 513.0 h |

## Sidon on any corpus

`restore` runs on every corpus with a `restore:` section and
`audio.restored_dir`. The output is `<restored_dir>/<file_id>.flac`, sample
exact against the input. With `audio.use: restored` (or `configs/abci/sidon`)
every later stage reads the restored files: `relabel`, `prep`, `dnsmos` and the
export's recordings. To restore only some relabel stages, set `relabel.audio`
per role instead (see [Choosing audio and stages per run](#choosing-audio-and-stages-per-run)).
On ABCI:

```bash
qsub -v RTYPE=rt_HG,CORPUS=sssd,SHARD=0,N_SHARDS=2 -o <log> jobs/abci/restore.sh   # one GPU per shard
jobs/abci/submit_relabel.sh sssd --restored
```

The Sidon checkpoints are not on ABCI yet. Copy
`/scratch/bbjs/cornell2/fisher/sidon_ckpt/{feature_extractor,decoder}_cuda.pt`
from Delta to `/groups/gai51740/aci19134xt/models/sidon/`. The ABCI configs set
`restore.gate: false`. The gate attenuates everything outside the reference
word times, which is the speech the reference ASR missed and the relabel step
is meant to recover. Fisher on ABCI is already restored and has no `restore:`
section.

## Parity

The port is validated against the scripts it replaces, not just tested:

```bash
tools/parity_prep.sh    fisher 20 4     # corpus, N recordings, N shards
tools/parity_prep.sh    candor 20 4
tools/parity_collect.sh fisher          # one aligned shard
tools/parity_collect.sh candor
tools/smoke_notsofar.sh                 # fixture-based; no legacy script exists
qsub -o <log> tools/parity_relabel.sh   # ABCI, CPU: relabel vs the standalone openyap-relabel run
```

`parity_prep.sh` builds the same subset with `scripts/prep_<corpus>.py` and with
`duplexdataprep`, then diffs the corpus trees with `--no-dereference` (so symlink
targets count, not just their presence) and compares the JSON reports key by
key. `parity_collect.sh` runs both collectors over an already-aligned shard and
compares uncompressed manifest bytes plus every report key except `output`.
`parity_relabel.sh` reruns segment, filter, split, MFA, finalize and DNSMOS on
conversations of the finished OpenYAP run. It does not rerun the GPU stages:
the old run's Nemotron and Granite outputs are copied in, so each later stage
gets the same inputs as before. It then compares each stage's output row by
row, exports the finished run, and smoke tests ingestion of the other four corpora.

Measured on this tree:

| check | result |
|---|---|
| prep fisher, 20 rec / 4 shards | 40 TextGrids identical, reports match |
| prep fisher, 200 rec / 8 shards | 400 TextGrids identical, reports match |
| prep candor, 20 rec / 4 shards | 40 TextGrids identical, 21,459 utterances, 155 turns resegmented into 549 |
| collect fisher, `out/fisher/shard000` (390 grids) | 36,939 supervisions, md5 `1e50c142…`, 99.593 % word coverage |
| collect candor, `out/candor/shard000` (84 grids) | 35,017 supervisions, md5 `745f0d24…`, 99.5 % word coverage |
| smoke notsofar, 2 sessions × 3 speakers (fixture) | 22 contract assertions, all pass |
| notsofar `dev_set`, real data | 201 TextGrids, 9,674 utterances, 0 markers surviving, 201 distinct tiers |
| relabel openyap, 3 conversations (6 streams) vs the standalone run | 220/220 segments with identical boundaries and reference text; filter status, cleaned text and final status identical for all 220; MFA word starts: median and p95 difference 0 ms, max 160 ms |
| DNSMOS on the same 6 streams | identical regions; OVRL within 0.02 on streams with ≥ 170 s of speech, up to 0.11 on a stream with 22 s. The word times in the manifests are rounded to 1 ms, and on that stream a one sample shift of two region edges alone changes OVRL from 2.203 to 2.092 |
| ingestion smoke test, 2 recordings each | sssd, candor (layout), fisher (from cuts), notsofar (dev_set): manifest, streams with word times, DNSMOS |

Any corpus added later should land with the same kind of check against whatever
it replaces.

## Status

| stage | state |
|---|---|
| `core.prep` — manifests → sharded MFA corpus | ported, parity-checked on Fisher + CANDOR |
| `core.collect` — TextGrids → supervisions + alignment | ported, parity-checked on Fisher + CANDOR |
| `core.config` — per-corpus YAML | new |
| `corpora.fisher` | ported |
| `corpora.candor` (+ `extract.py`) | ported |
| `corpora.notsofar` (+ `manifest.py`) | ported, run on the real `dev_set` (36 sessions / 201 channels) |
| `corpora.openyap` | new; pilot run end to end (4 conversations → 10 FastMSS meetings); now `corpora.duplex` |
| `corpora.duplex` (+ `manifest.py`), `corpora.sssd` | the shared duplex layout adapter; SSSD added |
| `relabel` | ported from `openyap-relabel`; full runs on OpenYAP, SSSD, CANDOR (standalone); parity on OpenYAP |
| ABCI ingestion | candor `from_tar.py`, fisher `from_cuts.py`, notsofar raw tree; smoke tested |
| `core.restore` — Sidon | ported from the Fisher restorer, any input rate; pilot 84x RT on A100; any corpus via `audio.restored_dir` |
| `core.dnsmos` | replaced by the relabel speech only protocol (CPU, one CSV per corpus) |
| `core.cuts` — CutSets in FastMSS's convention | ported from `build_cutsets.py` |
| `corpora.librispeech` | next |
| `core.gating` | a post-restoration gate lives in `core.restore` (floor, not zero); see below |
| filter policy / FastMSS source prep | still in the MFA repo's `scripts/` (`prep_meeting_source.py`) |

The MFA repo's `scripts/` are still what the production pipeline runs; nothing
was switched over.

## Design notes carried over

- **TextGrid writing is deliberately hand-rolled.** praatio splits long-form
  files on `re.split(r"item ?\[")`, so a transcript containing "item [" — Fisher's
  "an item [lipsmack]" — fabricates a tier and the file silently fails to load in
  MFA. `_praatio_safe` rewrites those brackets to angle brackets, which are in
  MFA's `brackets` config too, so the token still maps to `spn`.
- **Sharding is round-robin over recordings**, so any single shard is a
  representative sample and `--array=0-2` is a valid smaller test. It keys on the
  recording ordinal, not the channel, so both sides of a conversation stay
  together.
- **One MFA "file" is one speaker's channel**, with a single-tier TextGrid, so
  long recordings are never chopped up on disk.
- **CANDOR resegmentation uses existing ASR word times only to pick cut points.**
  Every alignment in the output is MFA's own.
- **Filtering is not part of prep.** Fisher's junk is textual (`[laughter]` is
  acoustically invisible — normal SNR, better alignment likelihood) and CANDOR's
  is acoustic (crosstalk), so the filter policy is measured per corpus and lives
  downstream.

## NOTSOFAR-1

**The data is on this cluster**, as a staging copy made for chime-utils:

    /scratch/bbjs/cornell2/CHiME6/tmp_chimeutils/notsofar1_gt_dev_old/
        dev_set/240130.1_dev_with_GT_delme/MTG/MTG_*/

That path is named `_old` / `_delme` and is not a durable home — re-download to
a permanent root and repoint `root:` before anything depends on it. `dev_set` is
also the only split here with audio: the chime-utils reformat under
`new_notsofar_train/` carries the train transcriptions (390 sessions, 103,505
segments) but its `audio/train` is empty.

Measured on the real `dev_set` (`duplexdataprep manifest` then `duplexdataprep prep`):

| | |
|---|---|
| sessions / close-talk channels | 36 / 201 |
| close-talk audio | 20.93 h, 16 kHz mono |
| segments | 10,473 → 9,674 kept, 799 dropped as pure annotation |
| speakers | 201 (from 12 alias strings — see below) |
| turns over `warn_turn_over` | 0; longest turn 8.0 s |
| segments unmatched to a headset | 0 |

Three things differ from Fisher and CANDOR:

- **It ships no manifests**, so `manifest.py` builds them from the raw tree
  first. Durations come from the wav headers via the stdlib `wave` module, so
  that stage needs no audio library.
- **Only the close-talk track is a corpus.** `mic: far` raises instead of
  emitting one "speaker channel" per array microphone — a far-field channel
  carries every speaker at once. Recording id, and therefore the MFA file stem,
  is `<split>__<session>__<ct_stem>`, which makes `stem_key` its own inverse;
  `manifest.py` refuses ids whose parts contain the separator rather than
  producing a stem it cannot invert.
- **Participant ids are per-meeting cast names, not people.** "Bert", "Ernie",
  "Olivia" are reused across sessions by different speakers: the 201 dev_set
  channels carry just 12 distinct alias strings, and "Bert" alone is 31
  different people in 31 meetings. Unscoped they collapse into one identity,
  which silently corrupts anything that samples distinct speakers — FastMSS
  would build "meetings" whose participants are the same person. `speaker_scope:
  session` (the default) scopes the alias to `<session>__<alias>`, which is the
  real identity because an alias *is* unique within a meeting.

### Text markers

NOTSOFAR annotates with angle-bracket tags in two shapes, and both are stripped
(`text.strip_all_markers`, on by default):

- standalone markers — `<ST/>` `<FILL/>` `<FILLlaugh/>` `<UNKNOWN/>` `<BA/>`
  `<ISSUE/>` `<SN/>` `<PAUSE/>`
- the paired `<PName>Bert</PName>`, which wraps a **real spoken name** — the
  tags go, the name stays a word

Listing markers one at a time was the earlier rule and it under-matched: a
dev_set run left 508 `<FILLlaugh/>`, 197 `<BA/>`, 189 `<PName>` pairs and 143
`<ISSUE/>` in the TextGrids, where MFA reads each as a bracketed token and maps
it to `spn` — charging real words' audio to a non-speech phone. Square-bracket
events are still left alone on purpose, so `spn` keeps that audio accounted for.

Turns that are *only* annotation become empty and are dropped as non-lexical
(799 of 10,473 in dev_set).

### Word times

The release **does** ship per-word times, as `word_timing` on each segment
(`[symbol, start, end]`, absolute recording seconds). Every one of the 9,674
lexical turns carries them. They are not used for alignment — MFA produces its
own — but `keep_word_timing` (default on) converts them to Lhotse's
`[symbol, start, duration]` and attaches them to the supervisions, where cut
construction and FastMSS's pause splitting can use them; marker tokens are
excluded so the alignment carries the same words the normalized text does.

They are *not* needed for resegmentation: NOTSOFAR turns are short (longest 8.0 s
in dev_set, 8.7 s in the train transcriptions, none over 20 s), so nothing is
split. Turns longer than `warn_turn_over` are counted and reported
(`turns_over_warn_length`) rather than silently handed to MFA.

## OpenYAP-1K

The Agentic Data Company duplex release: 865 complete conversations, 518 h,
one mono 48 kHz FLAC per speaker on a shared timeline, 239 corpus-wide speaker
ids (no scoping needed), per-word ASR times, and a DNSMOS series on the raw audio.

**It ships no turn table**, so `duplexdataprep manifest openyap` builds utterances from
the word times: a pause of ≥ 1.0 s ends one, anything over 20 s is cut at its
widest pause, and each is padded — never past the midpoint to a neighbour. The
supervision manifest *is* the segmentation: `collect` buckets MFA's words back
into exactly these spans. The full release gives 349,071 utterances.

**Pad is 0.3 s, measured.** Aligning the same pilot four ways (Sidon gated / Sidon
ungated / raw 48 kHz, at 0.1 s and 0.3 s pad), a 0.1 s pad left MFA's first or
last word pinned to the interval edge in 13–20% of utterances — the ASR's word
times clip short backchannels, and MFA cannot place a word outside its interval.
0.3 s brought that to 4–7%. The post-restoration gate made no difference to
alignment, and Sidon vs raw audio moved word ends by ~10 ms median.

Pilot, 4 conversations / 8 channels / 2.06 h:

| stage | result |
|---|---|
| restore (Sidon, 48 → 24 kHz) | 8/8, sample-exact length; 84x RT, plus ~6.5 min model load from Lustre |
| MFA + collect | 718/718 utterances with words, 0 OOV |
| DNSMOS OVRL, raw → restored | +0.11 to +0.53; an already-clean channel −0.03 |
| DNSMOS cost | 11 min on raw 48 kHz vs 2 min on the 24 kHz output |
| cuts → FastMSS | 10 × 600 s clean meetings, 3–6 speakers |

Raw-audio DNSMOS agrees with the release's own shipped medians to within ~0.2,
so the protocol (12 × 10 s speech-dense windows) measures the same thing.

## Planned: `core.gating`

Zero (taper, really) the regions outside each speaker's oracle segmentation
before alignment, so a restored close-talk channel stops carrying its
neighbours. Three things it has to get right:

1. **Not literal zero.** Log-energy features floor out on exact silence and a
   hard edge is a wideband click the acoustic model can read as a spurious
   phone. 5–10 ms cosine ramps into a ~-60 dBFS floor.
2. **Between-turn leakage only.** Another speaker bleeding through *during* your
   turn is inside your segment and survives gating. Channel-quality filtering is
   still needed.
3. **Say which audio the cuts point at.** Gated audio is the right FastMSS
   source; that makes it canonical and the manifest `sources` must reflect it.

Restore (Sidon) first, then gate — a restoration model fed digital silence
invents content in it, and gating afterwards removes leakage the restorer just
enhanced.
