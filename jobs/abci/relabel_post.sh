#!/bin/bash
#PBS -P gai51740
#PBS -q R9920261300
#PBS -l select=1
#PBS -v RTYPE=rt_HC
#PBS -l walltime=24:00:00
#PBS -k oed
#PBS -N ddp_rl_post
#PBS -j oe
# Relabel stages 4-6 per shard on one CPU node: agreement filter -> split at pauses (per-stream
# TextGrid corpus) -> G2P for OOVs -> MFA align -> final labels. Then the run summary, the DNSMOS
# stream filter (if relabel.dnsmos_csv exists) and the Lhotse export. Shards with a final summary are skipped.
source $HOME/code/DuplexDataPrep/jobs/abci/env.sh
export PATH=$MFA_ENV/bin:$PATH
MP=$MFA_ENV/bin/python
FINAL_DIR=${FINAL_DIR:-final}
BASE=$(find "$MFA_ROOT_DIR/pretrained_models/dictionary" -name 'english_mfa.dict' | head -1)
[ -n "$BASE" ] || { echo "english_mfa.dict not found under $MFA_ROOT_DIR"; exit 1; }
cd $DDP_ROOT
for RUN in $(shard_list); do
  S=${RUN##*_}; M=$RUN/mfa
  [ -s "$RUN/$FINAL_DIR/summary.md" ] && { echo "$(basename $RUN) done"; continue; }
  for f in segments.jsonl hyp_nemotron_verbatim.jsonl hyp_granite.jsonl; do
    [ -s "$RUN/$f" ] || { echo "$(basename $RUN): missing $f, skipping"; continue 2; }
  done
  stamp "$(basename $RUN)"
  timeout 2h $PY_GRANITE -m duplexdataprep relabel filter $CORPUS --shards $S > "$RUN/filter.log" 2>&1 \
    || { echo "$(basename $RUN): filter failed, see $RUN/filter.log"; continue; }
  timeout 2h $MP -m duplexdataprep relabel split $CORPUS --shards $S > "$RUN/split.log" 2>&1 \
    || { echo "$(basename $RUN): split failed, see $RUN/split.log"; continue; }
  $MP -m duplexdataprep relabel mfa-prep $CORPUS --shards $S --base-dict "$BASE" > /dev/null
  if [ -s "$M/oov_g2p.txt" ]; then
    timeout 1h mfa g2p "$M/oov_g2p.txt" english_us_mfa "$M/oov_g2p.dict" --clean -j 8 > "$M/g2p.log" 2>&1 \
      || echo "$(basename $RUN): G2P failed or timed out, OOV words aligned as unknown"
  fi
  $MP -m duplexdataprep relabel mfa-dict $CORPUS --shards $S --base-dict "$BASE" > /dev/null
  timeout 10h mfa align "$M/corpus_stream" "$M/custom_stream.dict" english_mfa "$M/aligned_stream" \
    -j $NWORK --clean --overwrite > "$M/align.log" 2>&1 \
    || { echo "$(basename $RUN): MFA failed, see $M/align.log"; tail -5 "$M/align.log"; continue; }
  timeout 1h $MP -m duplexdataprep relabel finalize $CORPUS --shards $S --final-dir $FINAL_DIR \
    | grep -E "^\| ok|^ok:" | sed "s|^|$(basename $RUN) |"
done
$PY_DATA -m duplexdataprep relabel summary $CORPUS --final-dir $FINAL_DIR | tail -3
CSV=$($PY_DATA -c "from duplexdataprep import get_source; from duplexdataprep.relabel.config import relabel_config; print(relabel_config(get_source('$CORPUS'))['dnsmos_csv'])")
if [ -s "$CSV" ]; then
  $PY_DATA -m duplexdataprep relabel dnsmos-filter $CORPUS --final-dir $FINAL_DIR | tail -8
  timeout 2h $PY_DATA -m duplexdataprep relabel export $CORPUS --final-dir $FINAL_DIR | tail -12
else
  echo "no DNSMOS scores at $CSV: run jobs/abci/dnsmos.sh, then 'relabel dnsmos-filter' and 'relabel export'"
fi
stamp "post done"
