#!/bin/bash
#PBS -P gai51740
#PBS -q R9920261300
#PBS -l select=1
#PBS -v RTYPE=rt_HG
#PBS -l walltime=3:00:00
#PBS -N oy_pilot
#PBS -j oe
#PBS -o /groups/gai51740/aci19134xt/openyap-relabel/logs/pilot.out
# Pilot: segment -> Nemotron (2 prompts, vLLM server) -> Granite -> agreement report. 1 GPU.
# Every step is resumable; resubmit to continue.
set -uo pipefail
P=$HOME/code/openyap-relabel
cd "$P/scripts"
export HF_HOME=/groups/gai51740/aci19134xt/cache/huggingface
export HF_HUB_OFFLINE=1
RUN=pilot
CONVS=$P/configs/pilot_conversations.txt
OUT=/groups/gai51740/aci19134xt/openyap-relabel/$RUN
G=$HOME/envs/granite/bin/python
N=$HOME/src/nemo-speech/.venv
echo "[$(date '+%F %T')] job ${PBS_JOBID:-local} on $(hostname)"; nvidia-smi -L

# 1) segmentation (CPU)
[ -f "$OUT/segments.jsonl" ] || $G segment.py --convs "$CONVS" --run $RUN || exit 1

# 2) Nemotron via vLLM server (settings from the model card; timestamps/MTP middleware omitted for now)
# FlashInfer (mamba backend) JIT-compiles kernels: needs nvcc (CUDA module, matches torch cu132) + ninja (venv)
source /etc/profile.d/modules.sh
module load cuda/13.2/13.2.1
export CUDA_HOME=${CUDA_HOME:-$(dirname $(dirname $(which nvcc)))}
export PATH=$N/bin:$PATH
export XDG_CACHE_HOME=/groups/gai51740/aci19134xt/cache VLLM_CACHE_ROOT=/groups/gai51740/aci19134xt/cache/vllm
which nvcc ninja
export VLLM_PLUGINS=nemo_speechlm VLLM_MAX_AUDIO_DECODE_DURATION_S=3600 VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=180
export VLLM_USE_V2_MODEL_RUNNER=0
"$N/bin/vllm" serve /groups/gai51740/aci19134xt/models/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B \
  --served-model-name nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B \
  --trust-remote-code --dtype bfloat16 --gpu-memory-utilization 0.90 \
  --max-model-len 65536 --max-num-batched-tokens 4096 --max-num-seqs 192 \
  --enable-chunked-prefill --no-enable-prefix-caching \
  --use-replayssm --mamba-backend flashinfer --mamba-cache-mode none \
  --mm-processor-cache-gb 0 --no-async-scheduling \
  --limit-mm-per-prompt '{"audio":{"count":6,"length":120000000}}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
  --reasoning-parser nemotron_v3 > "$OUT/vllm_server.log" 2>&1 &
SERVER=$!
for i in $(seq 1 180); do
  curl -sf http://127.0.0.1:8000/health >/dev/null && break
  kill -0 $SERVER 2>/dev/null || { echo "vLLM server died, see $OUT/vllm_server.log"; tail -30 "$OUT/vllm_server.log"; exit 1; }
  sleep 10
done
curl -sf http://127.0.0.1:8000/health >/dev/null || { echo "vLLM server not ready after 30 min"; kill $SERVER; exit 1; }
echo "[$(date '+%F %T')] vLLM server ready"
"$N/bin/python" run_nemotron.py --run $RUN --prompts verbatim,nearmic
kill $SERVER; wait $SERVER 2>/dev/null

# 3) Granite
$G run_granite.py --run $RUN

# 4) agreement report
$G agreement.py --run $RUN --convs "$CONVS"
echo "[$(date '+%F %T')] pilot done -> $OUT/report.md"
