#!/bin/bash
#PBS -P gai51740
#PBS -q R9920261300
#PBS -l select=1
#PBS -v RTYPE=rt_HC
#PBS -l walltime=2:00:00
#PBS -N oy_bleed
#PBS -j oe
#PBS -o /groups/gai51740/aci19134xt/openyap-relabel/logs/bleed_check.out
# Direct bleed measurement (envelope tracking + GCC-PHAT) on the 5 pilot convs + 100 random convs. CPU only.
set -uo pipefail
source /etc/profile.d/modules.sh; module load python/3.12/3.12.9
cd $HOME/code/openyap-relabel/scripts
echo "[$(date '+%F %T')] job ${PBS_JOBID:-local} on $(hostname), ${NWORK:-32} cpus"
$HOME/envs/granite/bin/python bleed_check.py --convs ../configs/pilot_conversations.txt --random 100 --run bleed
echo "[$(date '+%F %T')] done"
