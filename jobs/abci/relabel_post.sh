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
# relabel.stages: granite false -> no hyp_granite needed; mfa false -> straight from filter to finalize;
# dnsmos false -> no dnsmos-filter, export keeps every stream.
source $HOME/code/DuplexDataPrep/jobs/abci/env.sh
export PATH=$MFA_ENV/bin:$PATH
MP=$MFA_ENV/bin/python
FINAL_DIR=${FINAL_DIR:-final}
BASE=$(find "$MFA_ROOT_DIR/pretrained_models/dictionary" -name 'english_mfa.dict' | head -1)
[ -n "$BASE" ] || { echo "english_mfa.dict not found under $MFA_ROOT_DIR"; exit 1; }
cd $DDP_ROOT
USE_GRANITE=$(plan_get stages.granite); USE_MFA=$(plan_get stages.mfa); USE_DNSMOS=$(plan_get stages.dnsmos)
stamp "stages: granite=$USE_GRANITE mfa=$USE_MFA dnsmos=$USE_DNSMOS; MFA audio $(plan_get audio.mfa)"
NEED="segments.jsonl hyp_nemotron_verbatim.jsonl"; [ "$USE_GRANITE" = 1 ] && NEED="$NEED hyp_granite.jsonl"
for RUN in $(shard_list); do
  S=${RUN##*_}; M=$RUN/mfa
  [ -s "$RUN/$FINAL_DIR/summary.md" ] && { echo "$(basename $RUN) done"; continue; }
  for f in $NEED; do
    [ -s "$RUN/$f" ] || { echo "$(basename $RUN): missing $f, skipping"; continue 2; }
  done
  stamp "$(basename $RUN)"
  timeout 2h $PY_GRANITE -m duplexdataprep relabel filter $CORPUS --shards $S > "$RUN/filter.log" 2>&1 \
    || { echo "$(basename $RUN): filter failed, see $RUN/filter.log"; continue; }
  if [ "$USE_MFA" = 1 ]; then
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
  fi
  timeout 1h $MP -m duplexdataprep relabel finalize $CORPUS --shards $S --final-dir $FINAL_DIR \
    | grep -E "^\| ok|^ok:" | sed "s|^|$(basename $RUN) |"
done
$PY_DATA -m duplexdataprep relabel summary $CORPUS --final-dir $FINAL_DIR | tail -3
CSV=$(plan_get dnsmos_csv)
if [ "$USE_DNSMOS" = 0 ]; then
  timeout 2h $PY_DATA -m duplexdataprep relabel export $CORPUS --final-dir $FINAL_DIR | tail -12
elif [ -s "$CSV" ]; then
  $PY_DATA -m duplexdataprep relabel dnsmos-filter $CORPUS --final-dir $FINAL_DIR | tail -8
  timeout 2h $PY_DATA -m duplexdataprep relabel export $CORPUS --final-dir $FINAL_DIR | tail -12
else
  echo "no DNSMOS scores at $CSV: run jobs/abci/dnsmos.sh, then 'relabel dnsmos-filter' and 'relabel export'"
fi
stamp "post done"
