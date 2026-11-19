#!/bin/bash
#PBS -P gai51740
#PBS -q R9920261300
#PBS -l select=1
#PBS -v RTYPE=rt_HG
#PBS -l walltime=12:00:00
#PBS -k oed
#PBS -N ddp_rl_nemo
#PBS -j oe
# Relabel stage 2: Nemotron 3.5 Transcribe (verbatim prompt) on every shard. ONE GPU, one vLLM server. Resumable.
source $HOME/code/DuplexDataPrep/jobs/abci/env.sh
N=$NEMO_VENV
module load cuda/13.2/13.2.1
export CUDA_HOME=${CUDA_HOME:-$(dirname $(dirname $(which nvcc)))}
export PATH=$N/bin:$PATH
export XDG_CACHE_HOME=$W/cache VLLM_CACHE_ROOT=$W/cache/vllm
export VLLM_PLUGINS=nemo_speechlm VLLM_MAX_AUDIO_DECODE_DURATION_S=3600 VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=180
export VLLM_USE_V2_MODEL_RUNNER=0
nvidia-smi -L
SLOG=$LOG/vllm_server_${PBS_JOBID:-local}.log
"$N/bin/vllm" serve $W/models/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B \
  --served-model-name nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B \
  --trust-remote-code --dtype bfloat16 --gpu-memory-utilization 0.90 \
  --max-model-len 65536 --max-num-batched-tokens 4096 --max-num-seqs 192 \
  --enable-chunked-prefill --no-enable-prefix-caching \
  --use-replayssm --mamba-backend flashinfer --mamba-cache-mode none \
  --mm-processor-cache-gb 0 --no-async-scheduling \
  --limit-mm-per-prompt '{"audio":{"count":6,"length":120000000}}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
  --reasoning-parser nemotron_v3 > "$SLOG" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null' EXIT
for i in $(seq 1 180); do
  curl -sf http://127.0.0.1:8000/health >/dev/null && break
  kill -0 $SERVER 2>/dev/null || { echo "vLLM server died, see $SLOG"; tail -30 "$SLOG"; exit 1; }
  sleep 10
done
curl -sf http://127.0.0.1:8000/health >/dev/null || { echo "vLLM server not ready after 30 min"; exit 1; }
stamp "vLLM server ready"
cd $DDP_ROOT
for RUN in $(shard_list); do
  timeout 6h $N/bin/python -m duplexdataprep relabel nemotron $CORPUS --shards ${RUN##*_} 2>&1 \
    | grep -E "done|Error|Traceback" | sed "s/^/$(basename $RUN) /"
done
stamp "nemotron done"
