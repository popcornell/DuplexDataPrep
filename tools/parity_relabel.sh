#!/bin/bash
#PBS -P gai51740
#PBS -q R9920261300
#PBS -l select=1
#PBS -v RTYPE=rt_HC
#PBS -l walltime=3:00:00
#PBS -k oed
#PBS -N ddp_parity
#PBS -j oe
# Parity of `duplexdataprep relabel` against the standalone openyap-relabel run it replaces.
# CPU only: the ASR stages are not re-run; the old run's Nemotron/Granite outputs are copied in
# (ids renamed), so every later stage is compared on identical inputs.
#   qsub -o <log> tools/parity_relabel.sh        (CONVS="conv_a conv_b" to choose others)
# Also smoke-tests manifest + streams + DNSMOS on 2 recordings of sssd, candor, fisher, notsofar.
# Everything is written under $P and removed at the end unless KEEP=1.
CORPUS=openyap source $HOME/code/DuplexDataPrep/jobs/abci/env.sh
P=$W/duplexdataprep/parity_${PBS_JOBID:-local}
OLD=$W/openyap-relabel/full/shard_00
CONVS=${CONVS:-"conv_056c1575b760 conv_ce844639a56c conv_186ab50d2dbd"}
mkdir -p $P; cd $DDP_ROOT
export OMP_NUM_THREADS=1
list() { printf '[%s]' "$(echo $1 | sed 's/ /, /g')"; }
cat > $P/openyap.yaml <<YAML
extends: $DDP_ROOT/configs/abci/openyap.yaml
conversations: $(list "$CONVS")
manifests: {dir: $P/manifests}
relabel: {out: $P/openyap, n_shards: 1, shard_lists: null, dnsmos_csv: $P/openyap/dnsmos.csv}
YAML
C="--config $P/openyap.yaml"
stamp "manifest + streams"
$PY_DATA -m duplexdataprep manifest openyap $C | tail -3
$PY_DATA -m duplexdataprep relabel streams openyap $C | tail -3
stamp "segment"
timeout 1h $PY_GRANITE -m duplexdataprep relabel segment openyap $C --workers 6 | tail -2
RUN=$P/openyap/shard_00
$PY_DATA - $OLD $RUN <<'PY'
import json, sys
old, run = sys.argv[1:]
ids = {json.loads(l)["stream"] for l in open(f"{run}/segments.jsonl")}
for name in ("hyp_nemotron_verbatim.jsonl", "hyp_granite.jsonl"):
    with open(f"{run}/{name}", "w") as f:
        for l in open(f"{old}/{name}"):
            r = json.loads(l)
            conv, spk, i = r["id"].rsplit("_", 2)
            if f"{conv}-{spk}" in ids:
                r["id"] = f"{conv}-{spk}_{i}"
                f.write(json.dumps(r) + "\n")
PY
stamp "filter, split, MFA, finalize"
$PY_GRANITE -m duplexdataprep relabel filter openyap $C > $RUN/filter.log 2>&1 || tail $RUN/filter.log
MP=$MFA_ENV/bin/python; export PATH=$MFA_ENV/bin:$PATH
BASE=$(find "$MFA_ROOT_DIR/pretrained_models/dictionary" -name 'english_mfa.dict' | head -1)
$MP -m duplexdataprep relabel split openyap $C > $RUN/split.log 2>&1; head -1 $RUN/split.log
$MP -m duplexdataprep relabel mfa-prep openyap $C --base-dict $BASE > /dev/null
[ -s $RUN/mfa/oov_g2p.txt ] && timeout 30m mfa g2p $RUN/mfa/oov_g2p.txt english_us_mfa $RUN/mfa/oov_g2p.dict --clean -j 4 > $RUN/mfa/g2p.log 2>&1
$MP -m duplexdataprep relabel mfa-dict openyap $C --base-dict $BASE > /dev/null
timeout 1h mfa align $RUN/mfa/corpus_stream $RUN/mfa/custom_stream.dict english_mfa $RUN/mfa/aligned_stream \
  -j 6 --clean --overwrite > $RUN/mfa/align.log 2>&1 || tail -5 $RUN/mfa/align.log
$MP -m duplexdataprep relabel finalize openyap $C > /dev/null
stamp "dnsmos"
timeout 1h $PY_DATA -m duplexdataprep dnsmos openyap $C --workers 6 | tail -4
stamp "compare"
$PY_DATA $DDP_ROOT/tools/parity_relabel.py $OLD $RUN $W/openyap-relabel/dnsmos_speech_streams.csv

stamp "legacy export (all 16 finished shards; streams outside the 3 conversations are unknown here)"
cat > $P/legacy.yaml <<YAML
extends: $DDP_ROOT/configs/abci/legacy/openyap.yaml
conversations: $(list "$CONVS")
manifests: {dir: $P/manifests}
relabel: {export_dir: $P/export}
YAML
timeout 30m $PY_DATA -m duplexdataprep relabel export openyap --config $P/legacy.yaml | grep -A12 '"recordings"' | head -16
$PY_DATA - $P/export/openyap_relabel_recordings.jsonl.gz $P/export/openyap_relabel_supervisions.jsonl.gz <<'PY'
import sys
from lhotse import RecordingSet, SupervisionSet
r = RecordingSet.from_file(sys.argv[1]); s = SupervisionSet.from_file(sys.argv[2])
print(f"lhotse reads export: {len(r)} recordings, {len(s)} supervisions")
PY

for c in sssd candor fisher notsofar; do
  stamp "smoke $c"
  case $c in notsofar) extra="split: dev_set";; *) extra="";; esac
  cat > $P/$c.yaml <<YAML
extends: $DDP_ROOT/configs/abci/$c.yaml
$extra
manifests: {dir: $P/manifests, root: $P/manifests, recordings: $P/manifests/${c}_rec.jsonl.gz, supervisions: $P/manifests/${c}_sup.jsonl.gz}
relabel: {out: $P/$c, n_shards: 1, shard_lists: null, dnsmos_csv: $P/$c/dnsmos.csv}
YAML
  timeout 30m $PY_DATA -m duplexdataprep manifest $c --config $P/$c.yaml --limit 2 2>&1 | grep -E '"(recordings|supervisions)"|Error|rror:' | head -4
  timeout 30m $PY_DATA -m duplexdataprep relabel streams $c --config $P/$c.yaml --limit 2 2>&1 | grep -E 'streams"|untimed|rror' | head -3
  timeout 30m $PY_DATA -m duplexdataprep dnsmos $c --config $P/$c.yaml --limit 2 --workers 4 2>&1 | grep -E 'scored"|median|rror' | head -3
  $PY_DATA -c "
import gzip, json
r=[json.loads(l) for l in gzip.open('$P/$c/shard_00/streams.jsonl.gz','rt')]
print('$c', [(x['stream'], x['session'], x['timed'], len(x['words'])) for x in r][:4])"
done
[ "${KEEP:-0}" = 1 ] || rm -rf $P
stamp "parity done"
