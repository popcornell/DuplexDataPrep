#!/bin/bash
#PBS -P gai51740
#PBS -q R9920261300
#PBS -l select=1
#PBS -v RTYPE=rt_HC
#PBS -l walltime=0:20:00
#PBS -N oy_spot
#PBS -j oe
#PBS -o /groups/gai51740/aci19134xt/openyap-relabel/logs/spotcheck.out
# Praat spot-check set (MFA vs provided word boundaries) from the pilot MFA run. CPU only.
set -euo pipefail
P=$HOME/code/openyap-relabel
$HOME/envs/mfa/bin/python $P/scripts/spotcheck.py --out /groups/gai51740/aci19134xt/openyap-relabel/pilot --data $P/data
