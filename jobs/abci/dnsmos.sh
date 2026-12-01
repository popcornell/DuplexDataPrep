#!/bin/bash
#PBS -P gai51740
#PBS -q R9920261300
#PBS -l select=1
#PBS -v RTYPE=rt_HC
#PBS -l walltime=12:00:00
#PBS -k oed
#PBS -N ddp_dnsmos
#PBS -j oe
# Speech-only DNSMOS P.835 per channel -> relabel.dnsmos_csv (resumable), on the
# audio the config selects (AUDIO=raw|restored overrides). CPU only.
# qsub -v RTYPE=rt_HC,CORPUS=<corpus>[,AUDIO=restored][,CONFIG_DIR=...] -o <log> jobs/abci/dnsmos.sh
source $HOME/code/DuplexDataPrep/jobs/abci/env.sh
set -e
export OMP_NUM_THREADS=1
cd $DDP_ROOT
timeout 11h $PY_DATA -m duplexdataprep dnsmos $CORPUS --workers $NWORK ${AUDIO:+--audio $AUDIO}
stamp "dnsmos done"
