#!/bin/bash
#PBS -P gai51740
#PBS -q R9920261300
#PBS -l select=1
#PBS -v RTYPE=rt_HG
#PBS -l walltime=16:00:00
#PBS -k oed
#PBS -N ddp_rl_gran
#PBS -j oe
# Relabel stage 3: Granite Speech 5.0 2B on every shard. ONE GPU. Resumable.
source $HOME/code/DuplexDataPrep/jobs/abci/env.sh
nvidia-smi -L
cd $DDP_ROOT
for RUN in $(shard_list); do
  timeout 8h $PY_GRANITE -m duplexdataprep relabel granite $CORPUS --shards ${RUN##*_} 2>&1 \
    | grep -E "done|failed|Error|Traceback" | sed "s/^/$(basename $RUN) /"
done
stamp "granite done"
