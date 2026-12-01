#!/bin/bash
#PBS -P gai51740
#PBS -q R9920261300
#PBS -l select=1
#PBS -v RTYPE=rt_HC
#PBS -l walltime=4:00:00
#PBS -N ddp_setup
#PBS -j oe
#PBS -k oed
# Build the relabel environments + download checkpoints (CPU job, no GPU needed).
# qsub -o /groups/gai51740/aci19134xt/duplexdataprep/logs/setup_envs.out jobs/abci/setup_envs.sh
# The `mfa` and `data` envs (MFA + praatio; lhotse, onnxruntime, scipy) already exist and are not built here.
#   ~/src/nemo-speech/.venv : NeMo Speech (main) + vLLM 0.32.0, per the Nemotron 3.5 Transcribe model card
#   ~/envs/granite          : transformers (Granite Speech 5.0), text normalization, WER, VAD
#   $WORK/models/...        : model checkpoints
# Idempotent: safe to resubmit.
set -euo pipefail
echo "[$(date '+%F %T')] job ${PBS_JOBID:-local} on $(hostname)"

WORK=/groups/gai51740/aci19134xt
export UV_CACHE_DIR=$WORK/cache/uv
export UV_PYTHON_INSTALL_DIR=$HOME/.local/share/uv/python   # uv-managed Python: no module/libpython dependency
export HF_HOME=$WORK/cache/huggingface
MODELS=$WORK/models
mkdir -p "$MODELS" "$HOME/src" "$HOME/envs"

# --- uv (from PyPI) -------------------------------------------------------------------------
if ! command -v uv >/dev/null; then
  python3 -m pip install --user -q uv
fi
export PATH=$HOME/.local/bin:$PATH
uv --version

# --- Nemotron: NeMo Speech main + vLLM 0.32.0 -----------------------------------------------
N=$HOME/src/nemo-speech
if [ ! -d "$N/.git" ]; then
  git clone -q https://github.com/NVIDIA-NeMo/Speech.git "$N"
fi
cd "$N"
echo "NeMo Speech commit: $(git rev-parse HEAD)"
[ -d .venv ] || uv venv -q --python 3.13 .venv
UV_PROJECT_ENVIRONMENT=$PWD/.venv uv sync -q --extra asr --extra vllm --locked --no-install-project
uv pip install -q --python .venv/bin/python --no-deps -e .
uv pip install -q --python .venv/bin/python --no-deps av==19.0.2 opencv-python-headless==5.0.0.93
uv pip install -q --python .venv/bin/python openai soundfile pyyaml
.venv/bin/python -c "import vllm, nemo; print('vllm', vllm.__version__, '| nemo', nemo.__version__)"

# --- Granite + pipeline tools ---------------------------------------------------------------
G=$HOME/envs/granite
[ -d "$G" ] || uv venv -q --python 3.12 "$G"
uv pip install -q --python "$G/bin/python" \
  torch torchaudio "transformers>=4.52.1" accelerate peft soundfile \
  nemo_text_processing jiwer silero-vad pandas tqdm huggingface_hub pyyaml
"$G/bin/python" -c "import torch, transformers, jiwer, nemo_text_processing; print('torch', torch.__version__, '| transformers', transformers.__version__)"

# --- Checkpoints ------------------------------------------------------------------------------
"$G/bin/hf" download nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B \
  --local-dir "$MODELS/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B"
"$G/bin/hf" download ibm-granite/granite-speech-5.0-2b \
  --local-dir "$MODELS/granite-speech-5.0-2b"
du -sh "$MODELS"/*

echo "[$(date '+%F %T')] setup done"
