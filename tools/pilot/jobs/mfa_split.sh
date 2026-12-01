#!/bin/bash
#PBS -P gai51740
#PBS -q R9920261300
#PBS -l select=1
#PBS -v RTYPE=rt_HC
#PBS -l walltime=2:00:00
#PBS -N oy_mfasplit
#PBS -j oe
#PBS -o /groups/gai51740/aci19134xt/openyap-relabel/logs/mfa_split.out
# Split segments at pauses >= 0.5 s (provided timestamps), rerun MFA on the pieces (Nemotron text),
# and compare with the whole-segment alignment against the provided timestamps. Needs mfa_pilot.sh.
set -euo pipefail
source /etc/profile.d/modules.sh; module load python/3.12/3.12.9
RUN=pilot
OUT=/groups/gai51740/aci19134xt/openyap-relabel/$RUN
P=$HOME/code/openyap-relabel
NJ=${NWORK:-32}
export MFA_ROOT_DIR=/groups/gai51740/aci19134xt/cache/mfa
MFAENV=$HOME/envs/mfa
export PATH=$MFAENV/bin:$PATH
echo "[$(date '+%F %T')] job ${PBS_JOBID:-local} on $(hostname), $NJ cpus"
cd "$P/scripts"
rm -rf "$OUT/mfa/corpus_split"
$HOME/envs/granite/bin/python split_segments.py --run $RUN --min_pause 0.5
mfa align "$OUT/mfa/corpus_split" "$OUT/mfa/custom.dict" english_mfa "$OUT/mfa/aligned_split" -j $NJ --clean --overwrite
"$MFAENV/bin/python" split_report.py --out "$OUT" --data "$P/data"
echo "[$(date '+%F %T')] done -> $OUT/mfa/split_report.md"
