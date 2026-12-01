#!/bin/bash
#PBS -P gai51740
#PBS -q R9920261300
#PBS -l select=1
#PBS -v RTYPE=rt_HC
#PBS -l walltime=2:00:00
#PBS -N oy_mfaprov
#PBS -j oe
#PBS -o /groups/gai51740/aci19134xt/openyap-relabel/logs/mfa_provided.out
# Second MFA pass on the PROVIDED text (same segments/audio as mfa_pilot.sh), then compare the
# Nemotron-text and provided-text alignments segment by segment. Needs mfa_pilot.sh to have run.
set -euo pipefail
source /etc/profile.d/modules.sh; module load python/3.12/3.12.9
RUN=pilot
OUT=/groups/gai51740/aci19134xt/openyap-relabel/$RUN
P=$HOME/code/openyap-relabel
G=$HOME/envs/granite/bin/python
NJ=${NWORK:-32}
export MFA_ROOT_DIR=/groups/gai51740/aci19134xt/cache/mfa
MFAENV=$HOME/envs/mfa
export PATH=$MFAENV/bin:$PATH
MFA="$MFAENV/bin/mfa"
echo "[$(date '+%F %T')] job ${PBS_JOBID:-local} on $(hostname), $NJ cpus"
BASE=$(find "$MFA_ROOT_DIR/pretrained_models/dictionary" -name 'english_mfa.dict' | head -1)

cd "$P/scripts"
rm -rf "$OUT/mfa/corpus_prov"
$G make_mfa_corpus.py --run $RUN --dict "$BASE" --source provided
if [ -s "$OUT/mfa/oov_prov.txt" ]; then
  "$MFA" g2p "$OUT/mfa/oov_prov.txt" english_us_mfa "$OUT/mfa/oov_prov.dict" --clean -j $NJ
fi
# dictionary = pretrained + G2P for OOVs of both texts (deduplicated)
"$MFAENV/bin/python" - "$BASE" "$OUT/mfa/custom_both.dict" "$OUT/mfa/oov.dict" "$OUT/mfa/oov_prov.dict" <<'PY'
import os, sys
base, out, *extra = sys.argv[1:]
seen = set()
with open(out, "w", encoding="utf8") as f:
    for path in [base] + [p for p in extra if os.path.exists(p)]:
        for ln in open(path, encoding="utf8"):
            c = ln.rstrip("\n").split("\t")
            if len(c) >= 2 and c[-1].strip() and (c[0], c[-1]) not in seen:
                seen.add((c[0], c[-1]))
                f.write(c[0] + "\t" + c[-1] + "\n")
PY
"$MFA" align "$OUT/mfa/corpus_prov" "$OUT/mfa/custom_both.dict" english_mfa "$OUT/mfa/aligned_prov" -j $NJ --clean --overwrite
"$MFAENV/bin/python" "$P/scripts/compare_alignments.py" --out "$OUT"
echo "[$(date '+%F %T')] done -> $OUT/mfa/compare.md"
