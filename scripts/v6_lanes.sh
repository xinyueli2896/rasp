#!/bin/bash
# The lane runner behind scripts/dana_v6_lanes.sbatch (see that file for usage).
# Kept out of the batch script itself: DANA's submit filter rejects batch
# scripts that contain idle or monitoring commands, and this one has to wait
# for its two background lanes.
set -uo pipefail

WORK="${WORK:?set WORK to the v6 work directory, e.g. \$PWD/v6}"
CONDA_ENV="${CONDA_ENV:-$WORK/env}"
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
STEMS="${STEMS:-finetune frozen lora trainar scratch}"
EVAL="${EVAL:-1}"
export SHIFT_AUG="${SHIFT_AUG:-1}"
DRIVER="${DRIVER:-./scripts/run_v6_stems.sh}"
LANE0="${LANE0:-}"
LANE1="${LANE1:-}"
DONE="$WORK/done_v6"
LOGS="$WORK/logs_v6"

PY="${PY:-$CONDA_ENV/bin/python}"
[[ -x "$PY" ]] || { echo "no interpreter at $PY" >&2; exit 1; }
"$PY" -c "import torch, transformers, pytorch_lightning, peft" 2>/dev/null \
  || { echo "$PY is missing the training stack" >&2; exit 1; }
cd "$REPO" || exit 1
export PATH="$(dirname "$PY"):$PATH"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export WORK
mkdir -p "$DONE" "$LOGS"

# The two GPUs SLURM gave this job, one per lane.
IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:-0,1}"
(( ${#GPUS[@]} >= 2 )) || GPUS=("${GPUS[0]}" "${GPUS[0]}")

echo "host    $(hostname)"
echo "repo    $REPO ($(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo '?'))"
echo "gpus    ${GPUS[*]}"
echo "stems   $STEMS"
echo "lane 0  $LANE0"
echo "lane 1  $LANE1"
echo "started $(date -Is)"

run_lane () {
  local lane="$1" gpu="$2" units="$3" unit tag data seed stem mark log ok
  for unit in $units; do
    IFS=: read -r tag data seed <<< "$unit"
    if [[ -z "$tag" || -z "$data" || -z "$seed" ]]; then
      echo "[lane $lane] bad unit '$unit' (want TAG:DATA:SEED)"; continue
    fi
    if [[ ! -s "$WORK/data/${data}_finetune.pt" ]]; then
      echo "[lane $lane] $tag s$seed: no $WORK/data/${data}_finetune.pt -- skipped"; continue
    fi
    ok=1
    for stem in $STEMS; do
      mark="$DONE/${tag}_s${seed}_${stem}"
      if [[ -e "$mark" ]]; then echo "[lane $lane] $tag s$seed $stem: already done"; continue; fi
      log="$LOGS/lane-${tag}-s${seed}-${stem}.log"
      echo "[lane $lane] $tag s$seed $stem: training on GPU $gpu  $(date '+%m-%d %H:%M')"
      if CUDA_VISIBLE_DEVICES="$gpu" TAG="$tag" DATA_PREFIX="$WORK/data/$data" \
         SEEDS="$seed" STEMS="$stem" STAGES=train PARALLEL=0 "$DRIVER" >| "$log" 2>&1; then
        touch "$mark"
        echo "[lane $lane] $tag s$seed $stem: done  $(date '+%m-%d %H:%M')"
      else
        ok=0
        echo "[lane $lane] $tag s$seed $stem: FAILED -- $log"
        grep -v '^$' "$log" | sed -e :a -e '$q;N;6,$D;ba' | sed 's/^/      /'
      fi
    done
    [[ "$EVAL" == 1 ]] || continue
    mark="$DONE/${tag}_s${seed}_eval"
    if [[ -e "$mark" ]]; then echo "[lane $lane] $tag s$seed eval: already done"; continue; fi
    if [[ "$ok" != 1 ]]; then echo "[lane $lane] $tag s$seed eval: waiting for the failed stem"; continue; fi
    log="$LOGS/lane-${tag}-s${seed}-eval.log"
    echo "[lane $lane] $tag s$seed eval on GPU $gpu  $(date '+%m-%d %H:%M')"
    if CUDA_VISIBLE_DEVICES="$gpu" TAG="$tag" DATA_PREFIX="$WORK/data/$data" \
       SEEDS="$seed" STEMS="$STEMS" STAGES=eval "$DRIVER" >| "$log" 2>&1; then
      touch "$mark"
      echo "[lane $lane] $tag s$seed eval: done -> $WORK/logs_$tag/table_s${seed}_T0.log"
    else
      echo "[lane $lane] $tag s$seed eval: FAILED -- $log"
      grep -v '^$' "$log" | sed -e :a -e '$q;N;6,$D;ba' | sed 's/^/      /'
    fi
  done
}

run_lane 0 "${GPUS[0]}" "$LANE0" &
p0=$!
run_lane 1 "${GPUS[1]}" "$LANE1" &
p1=$!
wait "$p0"; wait "$p1"
echo "finished $(date -Is)"
