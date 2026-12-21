#!/bin/bash
# Build the v7 dataset on DANA's CPU partition: scan the LA MIDI corpus for
# spans whose every 4-bar cycle has the roots of I-IV-V-I, I-ii-V-I or
# I-vi-ii-V (prepare_v4_data --rule v7, bass + chord tracks), then keep the
# cycles whose chords match on the span's tonic chord (prepare_v7_data), then
# score the data against itself (v6_eval --data_only must read 1.000).
#
#   WORK=/nfs-stor/xinyue.li/rasp/v6 CONDA_ENV=$WORK/env \
#       sbatch -o $WORK/logs/v7data-%j.out scripts/dana_v7_data.sbatch
#
# A new scan, not a rebuild: the v4-v6 stages hold only I-IV-V-I spans. It
# reads every corpus member once (hours), into its own stage
# $WORK/stage_chordal_v7; RESUMABLE -- if the job hits its limit, submit it
# again unchanged. The zip is re-downloaded only if $WORK/LAMD lacks it.
#
#   HOLD_OUT="F# D#m G# Fm"   held-out tonic chords (v6's default)
#   MIN_BARS=8                the training window's floor
#   MAX_FILES=2000            a probe run over the first 2000 members
#
# No QoS is set: cscc-cpu-p's own applies. No idle or monitoring commands in
# here (DANA's submit filter rejects those).

#SBATCH --job-name=v7data
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --partition=cscc-cpu-p
#SBATCH --time=12:00:00

set -euo pipefail
WORK="${WORK:?set WORK, e.g. /nfs-stor/xinyue.li/rasp/v6}"
CONDA_ENV="${CONDA_ENV:-$WORK/env}"
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
UPSTREAM="${UPSTREAM:-$WORK/mald-upstream}"
HOLD_OUT="${HOLD_OUT:-F# D#m G# Fm}"
MIN_BARS="${MIN_BARS:-8}"
MAX_FILES="${MAX_FILES:-0}"
OUT="${OUT:-$WORK/data/v7_chordal}"
PY="${PY:-$CONDA_ENV/bin/python}"
ZIP_NAME=Los-Angeles-MIDI-Dataset-Ver-4-0-CC-BY-NC-SA.zip
ZIP="$WORK/LAMD/$ZIP_NAME"
[[ -x "$PY" ]] || { echo "no interpreter at $PY" >&2; exit 1; }
[[ -f "$REPO/midi_adapter/prepare_v7_data.py" ]] \
  || { echo "REPO=$REPO has no prepare_v7_data.py: check out the v7 branch" >&2; exit 1; }
mkdir -p "$WORK"/{LAMD,data,tmp,logs}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export JOBLIB_TEMP_FOLDER="$WORK/tmp" HF_HOME="$WORK/hf_home"
JOBS="${SLURM_CPUS_PER_TASK:-8}"
cd "$REPO"
echo "repo $REPO ($(git rev-parse --short HEAD 2>/dev/null || echo '?'))  started $(date -Is)"

[[ -d "$UPSTREAM/.git" ]] \
  || git clone --depth 1 https://github.com/instr3/MIDI-AutoLabel-Dataset "$UPSTREAM"
if [[ ! -s "$ZIP" ]]; then
  "$PY" -c "from huggingface_hub import hf_hub_download as d; print(d(repo_id='projectlosangeles/Los-Angeles-MIDI-Dataset', filename='$ZIP_NAME', repo_type='dataset', local_dir='$WORK/LAMD'))"
fi

scan=(--midi_zip "$ZIP" --upstream "$UPSTREAM" --jobs "$JOBS" --batch 2000
      --rule v7 --tracks chordal --stage_dir "$WORK/stage_chordal_v7"
      --min_bars "$MIN_BARS" --out_prefix "$WORK/data/v7_roots")
[[ "$MAX_FILES" != 0 ]] && scan+=(--max_files "$MAX_FILES")
echo "=== 1. scan (roots of the three progressions, per cycle) ==="
"$PY" -m midi_adapter.prepare_v4_data "${scan[@]}" 2>&1 | tee -a "$WORK/logs/v7_scan.log"

echo "=== 2. chords: keep cycles that play a progression on the tonic chord ==="
# shellcheck disable=SC2086  -- HOLD_OUT is a list of chord names
"$PY" -m midi_adapter.prepare_v7_data --stage "$WORK/stage_chordal_v7" \
  --out_prefix "$OUT" --hold_out $HOLD_OUT --min_bars "$MIN_BARS" \
  2>&1 | tee "$WORK/logs/v7_data.log"

echo "=== 3. the scorer on the data itself: chord_acc must be 1.000 ==="
"$PY" -m midi_adapter.v6_eval --data_prefix "$OUT" --data_only \
  --rule_mode ruleset_compiled --beats_per_chord 16 \
  --n_prompt_beats 16 --n_gen_beats 112 2>&1 | tee "$WORK/logs/v7_data_selftest.log"
echo "finished $(date -Is)"
