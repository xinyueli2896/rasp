#!/usr/bin/env bash
# The v7 experiment: v6's stems and protocol, with the v7 rule SET.
#
#   every 4-bar cycle plays I-IV-V-I, I-ii-V-I or I-vi-ii-V, chosen anew
#   per cycle; the rule model (models/rasp_compiled_rule_set.py) tracks which
#   progressions the cycle's played bars still allow
#
#   ./scripts/run_v7_stems.sh                    # train, then the table
#   STAGES=eval ./scripts/run_v7_stems.sh        # table only
#
# Only the rule and the data differ from v6; run_v6_stems.sh does the rest,
# so the configuration (16-subbeat bars, 128-subbeat windows, 16 + 112 probe,
# seen_acc selection on the trained tonics, KEY_SELECT=first, RULE_RATE=bar)
# is v6's and the tables compare. v6_eval scores each generated bar against
# the chords still possible in its cycle and adds a table of which
# progression each generated cycle played.
#
# Stems: finetune (no adapter, no rule model -- the baseline) and the four FA
# arms frozen, lora, trainar, scratch. noinput is not defined for chord rules.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export WORK="${WORK:-$REPO/v6}"
export TAG="${TAG:-v7}"
export DATA_PREFIX="${DATA_PREFIX:-$WORK/data/v7_chordal}"
export RULE_MODE="${RULE_MODE:-ruleset_compiled}"
export STEMS="${STEMS:-finetune frozen lora trainar scratch}"
export SHIFT_AUG="${SHIFT_AUG:-1}"
exec "$REPO/scripts/run_v6_stems.sh" "$@"
