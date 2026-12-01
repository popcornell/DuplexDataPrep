#!/bin/bash
#PBS -P gai51740
#PBS -q R9920261300
#PBS -l select=1
#PBS -v RTYPE=rt_HC
#PBS -l walltime=12:00:00
#PBS -k oed
#PBS -N ddp_rl_seg
#PBS -j oe
# Relabel stage 1: 16 kHz stream copies + VAD segmentation, shard after shard, one CPU node.
# Needs the stream tables (prepare.sh). Skips shards that already have segments.jsonl.
source $HOME/code/DuplexDataPrep/jobs/abci/env.sh
export OMP_NUM_THREADS=1
cd $DDP_ROOT
for RUN in $(shard_list); do
  [ -s "$RUN/segments.jsonl" ] && { echo "$(basename $RUN) done"; continue; }
  timeout 3h $PY_GRANITE -m duplexdataprep relabel segment $CORPUS --shards ${RUN##*_} --workers $NWORK \
    > "$RUN.segment.log" 2>&1 \
    && stamp "$(basename $RUN): $(grep -m1 '^wrote' $RUN.segment.log)" \
    || { echo "$(basename $RUN) FAILED, see $RUN.segment.log"; tail -5 "$RUN.segment.log"; exit 1; }
done
stamp "segmentation done"
