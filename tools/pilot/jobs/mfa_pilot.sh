#!/bin/bash
#PBS -P gai51740
#PBS -q R9920261300
#PBS -l select=1
#PBS -v RTYPE=rt_HC
#PBS -l walltime=3:00:00
#PBS -N oy_mfa
#PBS -j oe
#PBS -o /groups/gai51740/aci19134xt/openyap-relabel/logs/mfa_pilot.out
# Agreement filter -> MFA corpus -> G2P for OOVs -> MFA align -> report. CPU only. Resumable.
set -euo pipefail
source /etc/profile.d/modules.sh; module load python/3.12/3.12.9
RUN=pilot
OUT=/groups/gai51740/aci19134xt/openyap-relabel/$RUN
P=$HOME/code/openyap-relabel
G=$HOME/envs/granite/bin/python
NJ=${NWORK:-32}
export MAMBA_ROOT_PREFIX=/groups/gai51740/aci19134xt/cache/micromamba
export MFA_ROOT_DIR=/groups/gai51740/aci19134xt/cache/mfa
MM=$HOME/.local/bin/micromamba
MFAENV=$HOME/envs/mfa
echo "[$(date '+%F %T')] job ${PBS_JOBID:-local} on $(hostname), $NJ cpus"

# 1) MFA env from conda-forge (official install route; PyPI kalpy-kaldi is source-only)
if [ ! -x "$MM" ]; then
  mkdir -p $HOME/.local/bin
  curl -sL https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C $HOME/.local bin/micromamba
fi
[ -x "$MFAENV/bin/mfa" ] || "$MM" create -y -p "$MFAENV" -c conda-forge montreal-forced-aligner python=3.12
MFA="$MFAENV/bin/mfa"
export PATH=$MFAENV/bin:$PATH   # MFA calls OpenFst/Kaldi binaries via PATH
"$MFA" version
for m in "acoustic english_mfa" "dictionary english_mfa" "g2p english_us_mfa"; do
  "$MFA" model download $m || true
done
DICT=$(find "$MFA_ROOT_DIR/pretrained_models/dictionary" -name 'english_mfa.dict' | head -1)
echo "dictionary: $DICT"

# 2) filter + corpus
cd "$P/scripts"
$G filter.py --run $RUN
rm -rf "$OUT/mfa/corpus"
$G make_mfa_corpus.py --run $RUN --dict "$DICT"

# 3) G2P for OOV words -> custom dictionary = pretrained + OOV pronunciations
if [ -s "$OUT/mfa/oov.txt" ]; then
  "$MFA" g2p "$OUT/mfa/oov.txt" english_us_mfa "$OUT/mfa/oov.dict" --clean -j $NJ
  "$MFAENV/bin/python" - "$DICT" "$OUT/mfa/oov.dict" "$OUT/mfa/custom.dict" <<'PY'
import sys
base, oov, out = sys.argv[1:]
with open(out, "w", encoding="utf8") as f:
    for ln in open(base, encoding="utf8"):            # drop probability columns -> "word<TAB>phones"
        c = ln.rstrip("\n").split("\t")
        if len(c) >= 2:
            f.write(c[0] + "\t" + c[-1] + "\n")
    for ln in open(oov, encoding="utf8"):
        c = ln.rstrip("\n").split("\t")
        if len(c) >= 2 and c[-1].strip():
            f.write(c[0] + "\t" + c[-1] + "\n")
PY
  DICT="$OUT/mfa/custom.dict"
fi

# 4) align
"$MFA" align "$OUT/mfa/corpus" "$DICT" english_mfa "$OUT/mfa/aligned" -j $NJ --clean --overwrite

# 5) report
"$MFAENV/bin/python" "$P/scripts/mfa_report.py" --out "$OUT" --data "$P/data"
echo "[$(date '+%F %T')] done -> $OUT/mfa/report.md"
