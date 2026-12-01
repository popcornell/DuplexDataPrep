#!/bin/bash
# Submit the relabel chain for one corpus (run on the login node; it only calls qsub):
#   [prepare] -> segment -> (nemotron, granite in parallel: 2 GPUs) -> post -> omniio; dnsmos runs beside segment.
# post exports only if the DNSMOS scores exist by then (they normally finish first).
#
#   jobs/abci/submit_relabel.sh <corpus> [--from segment|nemotron|post|omniio] [--restored]
#     --restored   use configs/abci/sidon (audio.use: restored; run restore.sh first)
#     --from X     skip the stages before X (e.g. the stream tables already exist)
# relabel.stages in the config decide which jobs exist: granite: false drops the Granite job,
# dnsmos: false the DNSMOS job (mfa: false is handled inside post). relabel.audio picks the audio per stage;
# restored audio must exist before prepare (jobs/abci/restore.sh).
# Extra env (EXTRACT=1, CLIPS=1, SHARDS=0,1, NWORK=..., CONFIG_DIR=<dir> instead of --restored) is passed
# through to the jobs.
set -euo pipefail
CORPUS=${1:?usage: submit_relabel.sh <corpus> [--from stage] [--restored]}; shift
FROM=prepare; CFG=${CONFIG_DIR:-$HOME/code/DuplexDataPrep/configs/abci}
while [ $# -gt 0 ]; do
  case $1 in
    --from) FROM=$2; shift 2 ;;
    --restored) CFG=$CFG/sidon; shift ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
J=$HOME/code/DuplexDataPrep/jobs/abci
PLAN=$(CONFIG_DIR=$CFG CORPUS=$CORPUS bash -c "source $J/env.sh >/dev/null; \$PY_DATA -m duplexdataprep relabel plan $CORPUS") \
  || { echo "relabel plan failed for $CORPUS"; exit 1; }
pget() { echo "$PLAN" | python3 -c 'import json,sys; v=json.load(sys.stdin)
for k in sys.argv[1].split("."): v=v[k]
print(int(v) if isinstance(v, bool) else v)' "$1"; }
USE_GRANITE=$(pget stages.granite); USE_DNSMOS=$(pget stages.dnsmos)
echo "audio per stage: $(echo "$PLAN" | python3 -c 'import json,sys; print(json.load(sys.stdin)["audio"])')"
echo "stages: granite=$USE_GRANITE mfa=$(pget stages.mfa) dnsmos=$USE_DNSMOS"
LOG=/groups/gai51740/aci19134xt/duplexdataprep/logs/$CORPUS; mkdir -p $LOG
V="CORPUS=$CORPUS,CONFIG_DIR=$CFG,SHARDS=${SHARDS:-all},NWORK=${NWORK:-32},EXTRACT=${EXTRACT:-0}"
[ -n "${CLIPS:-}" ] && V="$V,CLIPS=$CLIPS"
sub() {  # sub <name> <rtype> <script> [depend]
  local dep=${4:+-W depend=afterok:$4}
  qsub -v RTYPE=$2,$V $dep -o $LOG/$1.out $J/$3
}
order="prepare segment nemotron post omniio"
reached=0; prev=""
for st in $order; do
  [ "$st" = "$FROM" ] && reached=1
  [ $reached = 1 ] || continue
  case $st in
    prepare)  prev=$(sub prepare rt_HC prepare.sh) ;;
    segment)  if [ "$USE_DNSMOS" = 1 ]; then d=$(sub dnsmos rt_HC dnsmos.sh "$prev"); echo "dnsmos: $d"; fi
              prev=$(sub segment rt_HC relabel_segment.sh "$prev") ;;
    nemotron) a=$(sub nemotron rt_HG relabel_nemotron.sh "$prev")
              if [ "$USE_GRANITE" = 1 ]; then b=$(sub granite rt_HG relabel_granite.sh "$prev"); prev="$a:$b"
              else prev=$a; fi ;;
    post)     prev=$(sub post rt_HC relabel_post.sh "$prev") ;;
    omniio)   prev=$(sub omniio rt_HC omniio.sh "$prev") ;;
  esac
  echo "$st: $prev"
done
echo "logs: $LOG"
