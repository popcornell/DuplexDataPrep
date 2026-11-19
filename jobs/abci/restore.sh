#!/bin/bash
#PBS -P gai51740
#PBS -q R9920261300
#PBS -l select=1
#PBS -v RTYPE=rt_HG
#PBS -l walltime=24:00:00
#PBS -k oed
#PBS -N ddp_restore
#PBS -j oe
# Sidon restoration of one corpus shard on ONE GPU -> audio.restored_dir.
# Idempotent: channels already written are skipped, so resubmitting continues.
# Needs the Sidon checkpoints at restore.feature_extractor / restore.decoder.
# qsub -v RTYPE=rt_HG,CORPUS=<corpus>,SHARD=0,N_SHARDS=1 -o <log> jobs/abci/restore.sh
source $HOME/code/DuplexDataPrep/jobs/abci/env.sh
SHARD=${SHARD:-0}; N_SHARDS=${N_SHARDS:-1}
export OMP_NUM_THREADS=8
nvidia-smi -L
cd $DDP_ROOT
timeout 23h50m $PY_GRANITE -u -m duplexdataprep restore $CORPUS --shard $SHARD --n-shards $N_SHARDS \
  --report $LOG/restore_$(printf %03d $SHARD)of$N_SHARDS.json
RC=$?; stamp "restore rc=$RC"; exit $RC
