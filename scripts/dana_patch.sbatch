#!/bin/bash
# X11 step 1: activation patching on the MIDI models without an adapter.
#   models  base (v0.42), finetune (cp_bass_ft_v6_s$FT_SEED), random init
#   pairs   key, phase, phase_after_I  (see midi_adapter/cadence_patching.py)
#
# Production QoS (the debug QoS gave no GPU last time):
#   WORK=$PWD/v6 CONDA_ENV=$PWD/v6/env sbatch -o $PWD/v6/logs_v6/patch-%j.out scripts/dana_patch.sbatch
# READOUT=downbeat|bar|both (default both: downbeat as in r1, plus the whole
# next bar). The whole-bar readout costs ~24 global passes per context.
# FOREIGN=1: copy-free pairs (phase sources and candidate bars from other pieces).
# SMOKE=1 runs 50 spans per split; its log gives the timing for the full run.
# MODELS="base finetune random" (default) picks the models, in this order. Our
# functional-alignment models (base model + adapter + rule model) are frozen,
# lora and trainar, read from $CKPT_DIR/cp_yy_<name>_v6_s$FT_SEED (override one
# with FA_RUN_<name>=<run dir or .ckpt>). They also get a rule swap: A's input
# with B's rule-model input (summary column rule_cf).
# Output: $OUT/summary.csv, $OUT/pairs.csv.

#SBATCH --job-name=v6patch
#SBATCH --output=v6patch-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=cscc-gpu-p
#SBATCH --time=12:00:00

set -euo pipefail
WORK="${WORK:?set WORK to the v6 work directory, e.g. \$PWD/v6}"
CONDA_ENV="${CONDA_ENV:-$WORK/env}"
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
PY="${PY:-$CONDA_ENV/bin/python}"
BASE_CKPT="${BASE_CKPT:-$WORK/cp_transformer_v0.42_size1_batch_48_schedule.epoch.00.fin.ckpt}"
DATA_PREFIX="${DATA_PREFIX:-$WORK/data/v6_chordal}"
FT_SEED="${FT_SEED:-1}"
FT_RUN="${FT_RUN:-$WORK/checkpoints_v6/cp_bass_ft_v6_s$FT_SEED}"
CKPT_DIR="${CKPT_DIR:-$WORK/checkpoints_v6}"
MODELS="${MODELS:-base finetune random}"
MODEL_ARGS=()
for m in $MODELS; do
  case "$m" in
    base)     MODEL_ARGS+=(--model "base=$BASE_CKPT") ;;
    finetune) MODEL_ARGS+=(--model "finetune=$FT_RUN") ;;
    random)   MODEL_ARGS+=(--model "random=random:0") ;;
    frozen|lora|trainar)
      v="FA_RUN_$m"; run="${!v:-$CKPT_DIR/cp_yy_${m}_v6_s$FT_SEED}"
      [[ -e "$run" ]] || { echo "MISSING $m run: $run (set FA_RUN_$m)" >&2; exit 1; }
      MODEL_ARGS+=(--model "$m=fa:$run") ;;
    *) echo "unknown model $m" >&2; exit 1 ;;
  esac
done
CTX_BARS="${CTX_BARS:-3}"
if [[ "${SMOKE:-0}" == 1 ]]; then OUT="${OUT:-$WORK/patch_r2_smoke}"; EXTRA=(--max_spans 50)
else OUT="${OUT:-$WORK/patch_r2_ctx$CTX_BARS}"; EXTRA=(); fi

[[ -x "$PY" ]] || { echo "no interpreter at $PY" >&2; exit 1; }
for f in "$BASE_CKPT" "${DATA_PREFIX}_finetune.pt" "${DATA_PREFIX}_unseen.pt"; do
  [[ -s "$f" ]] || { echo "MISSING: $f" >&2; exit 1; }
done
[[ " $MODELS " != *" finetune "* || -d "$FT_RUN" ]] || { echo "MISSING finetune run dir: $FT_RUN" >&2; exit 1; }
cd "$REPO"
echo "host $(hostname)  repo $(git rev-parse --short HEAD 2>/dev/null || echo '?')  out $OUT"
nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0}" --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
if ! "$PY" -c "import sys, torch; sys.exit(not torch.cuda.is_available())"; then
  echo "no GPU visible to torch (CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-}')" >&2; exit 1
fi
echo "started $(date -Is)"
"$PY" -m midi_adapter.cadence_patching --data_prefix "$DATA_PREFIX" --out_dir "$OUT" \
    --ctx_bars "$CTX_BARS" --readout "${READOUT:-both}" --bar_batch "${BAR_BATCH:-8}" --patch_steps "${PATCH_STEPS:-last}" \
    "${MODEL_ARGS[@]}" --base_ckpt "$BASE_CKPT" \
    "${EXTRA[@]}" $([[ "${FOREIGN:-0}" == 1 ]] && echo --foreign)
echo "finished $(date -Is)"
