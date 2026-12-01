# Sourced by every jobs/abci script. Paths of the ABCI environments and caches.
#   CORPUS       corpus name (required by the scripts)
#   CONFIG_DIR   config directory (default configs/abci; configs/abci/sidon for restored runs)
#   SHARDS       relabel shards, `all` or a comma list (default all)
#   NWORK        CPU workers (default 32; never $(nproc), it returns 1 on some rt_HC nodes)
set -uo pipefail
source /etc/profile.d/modules.sh
module load python/3.12/3.12.9
W=/groups/gai51740/aci19134xt
export DDP_ROOT=${DDP_ROOT:-$HOME/code/DuplexDataPrep}
export DUPLEXDATAPREP_CONFIG_DIR=${CONFIG_DIR:-$DDP_ROOT/configs/abci}
export PYTHONPATH=$DDP_ROOT PYTHONNOUSERSITE=1
export HF_HOME=$W/cache/huggingface HF_HUB_OFFLINE=1
export NEMO_TN_CACHE=$W/cache/nemo_text_processing
export MFA_ROOT_DIR=$W/cache/mfa
PY_DATA=$HOME/envs/data/bin/python          # lhotse, onnxruntime, scipy, soundfile
PY_GRANITE=$HOME/envs/granite/bin/python    # torch, torchaudio, transformers, silero-vad, jiwer, nemo_text_processing
NEMO_VENV=$HOME/src/nemo-speech/.venv       # vLLM 0.32 + NeMo Speech, openai
MFA_ENV=$HOME/envs/mfa                      # mfa, praatio
NWORK=${NWORK:-32}
SHARDS=${SHARDS:-all}
CORPUS=${CORPUS:?set CORPUS}
LOG=$W/duplexdataprep/logs/$CORPUS
mkdir -p "$LOG"
shard_list() {    # relabel shard dirs of this corpus/config, one per line
  $PY_DATA -m duplexdataprep relabel paths "$CORPUS" --shards "$SHARDS" | $PY_DATA -c 'import json,sys; print("\n".join(json.load(sys.stdin)))'
}
plan_get() {      # plan_get stages.granite -> 1/0; plan_get audio.asr -> raw|restored (relabel plan of this corpus)
  $PY_DATA -m duplexdataprep relabel plan "$CORPUS" | $PY_DATA -c '
import json, sys
v = json.load(sys.stdin)
for k in sys.argv[1].split("."):
    v = v[k]
print(int(v) if isinstance(v, bool) else v)' "$1"
}
stamp() { echo "[$(date '+%F %T')] $*"; }
stamp "job ${PBS_JOBID:-local} on $(hostname); corpus $CORPUS; config $DUPLEXDATAPREP_CONFIG_DIR"
