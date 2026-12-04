#!/bin/bash
# Train (and then evaluate) several v6 (split, seed) units in ONE job on TWO
# GPUs: one "lane" per GPU, each lane working through its own list of units.
#
# Why: cscc-gpu-qos caps SUBMITTED jobs at 2 per user, but a job may hold more
# than one GPU. Two of these jobs use 4 GPUs with only 2 submissions.
#
#   LANE0="v6_relative:v6_chordal:2 v6_parallel:v6pair_chordal:2" \
#   LANE1="v6_both:v6_both_chordal:2 v6_major:v6_major_chordal:2" \
#   WORK=$PWD/v6 CONDA_ENV=$PWD/v6/env \
#   sbatch -J v6-s2 -o $PWD/v6/logs_v6/lanes-s2-%j.out scripts/dana_v6_lanes.sbatch
#
# A unit is TAG:DATA:SEED, DATA being the prefix under $WORK/data (no _finetune.pt).
# Within a unit every stem trains in turn (STEMS, default all five), then the
# unit's eval runs on the same GPU, so tables arrive as each unit finishes.
#
# RESUMABLE. Each stem that trains successfully, and each finished eval, leaves
# a marker in $WORK/done_v6/. Resubmitting the SAME command after a timeout or a
# crash skips everything already marked; only the stem that was interrupted
# starts again. A stem that fails is reported and the lane moves on; the unit's
# eval then runs once a resubmission has trained the missing stem.
#
#   SHIFT_AUG=1 (default here)   pitch-shift augmentation, as in every v6 split
#   STEMS="frozen lora"          fewer stems
#   EVAL=0                       train only

#SBATCH --job-name=v6lanes
#SBATCH --output=v6lanes-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --partition=cscc-gpu-p
#SBATCH --time=24:00:00

set -uo pipefail
exec bash "${SLURM_SUBMIT_DIR:-$PWD}/scripts/v6_lanes.sh"
