#!/bin/bash
#PBS -P gai51740
#PBS -q R9920261300
#PBS -l select=1
#PBS -v RTYPE=rt_HC
#PBS -l walltime=12:00:00
#PBS -k oed
#PBS -N ddp_omniio
#PBS -j oe
# Final labels -> OMNIIO archive at relabel.omniio_dir (streams/ + segments.parquet + streams.parquet;
# CLIPS=1 also writes clips/). Resumable: ids already archived are skipped. CPU only, absynth env (omniio).
# qsub -v RTYPE=rt_HC,CORPUS=<corpus>[,CLIPS=1][,CONFIG_DIR=...] -o <log> jobs/abci/omniio.sh
source $HOME/code/DuplexDataPrep/jobs/abci/env.sh
set -e
PY_OMNIIO=$HOME/envs/absynth/bin/python
cd $DDP_ROOT
timeout 11h $PY_OMNIIO -m duplexdataprep relabel omniio $CORPUS --workers $NWORK ${CLIPS:+--clips} | tail -25
stamp "omniio done"
