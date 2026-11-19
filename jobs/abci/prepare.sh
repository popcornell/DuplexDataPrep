#!/bin/bash
#PBS -P gai51740
#PBS -q R9920261300
#PBS -l select=1
#PBS -v RTYPE=rt_HC
#PBS -l walltime=24:00:00
#PBS -k oed
#PBS -N ddp_prepare
#PBS -j oe
# Ingest one corpus on ABCI, then write the relabel stream tables:
#   openyap / sssd  manifest from the duplex layout (sssd: extract first if the layout is missing)
#   candor          extract --from-tar (skips finished conversations), manifest from the layout
#   fisher          manifest from the Delta MFA cuts + Sidon audio
#   notsofar        manifest from the raw release (split from the config)
# qsub -v RTYPE=rt_HC,CORPUS=<corpus> -o <log> jobs/abci/prepare.sh   (or jobs/abci/submit_relabel.sh)
source $HOME/code/DuplexDataPrep/jobs/abci/env.sh
set -e
export OMP_NUM_THREADS=1
cd $DDP_ROOT
case $CORPUS in
  sssd)   [ "${EXTRACT:-0}" = 1 ] && timeout 12h $PY_DATA -m duplexdataprep extract sssd --jobs $NWORK --report $LOG/extract.json ;;
  candor) [ "${EXTRACT:-0}" = 1 ] && timeout 20h $PY_DATA -m duplexdataprep extract candor --from-tar --jobs $NWORK --report $LOG/extract.json ;;
esac
stamp "manifest"
timeout 6h $PY_DATA -m duplexdataprep manifest $CORPUS --report $LOG/manifest.json | tail -20
stamp "relabel streams"
timeout 3h $PY_DATA -m duplexdataprep relabel streams $CORPUS ${OVERWRITE:+--overwrite}
stamp "prepare done"
