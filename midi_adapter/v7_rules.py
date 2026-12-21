"""
The v7 rule, stated once for the data builder, the training probe and the
evaluation: every 4-bar cycle plays ONE of three progressions, chosen anew
each cycle (xinyue, 2026-12-20).

    I-IV-V-I      C  F  G  C        Am Dm E  Am
    I-ii-V-I      C  Dm G  C        Am Bm E  Am     (ii° read by its third)
    I-vi-ii-V     C  Am Dm G        Am F  Bm E      (VI major in minor)

The chords come from models/rasp_compiled_rule_set.py (PROG and REAL), so the
data, the rule model and the scorer cannot disagree about them. Within a
cycle the bars played so far eliminate the progressions they contradict; a
bar is ALLOWED if some progression still alive plays it there. The three
progressions differ by root at every bar where they differ at all, so the
progression of a cycle is fixed by its roots alone.
"""
from __future__ import annotations

from models.rasp_compiled_rule_set import (
    DEFAULT_RULES, build_prog, build_real, alive_rules,
)
from models.chord_tracr_rule_model import N_ROOTS, chord_index

RULES = DEFAULT_RULES
CYCLE_BARS = 4


class V7Rules:
    def __init__(self, rules=RULES, minor_pattern: str = 'harmonic'):
        self.rules = tuple(rules)
        self.prog = build_prog(rules)                       # (R, 4) numeral
        self.real = build_real(minor_pattern)               # (24, 5) chord
        R = len(rules)
        # (R, 24, 4) chord each progression plays on each tonic chord
        self.cadences = self.real[:, self.prog].permute(1, 0, 2).contiguous()
        # root offsets per progression, for a major and a minor tonic
        self.root_patterns = {
            minor: [tuple(int(self.cadences[r, chord_index(0, minor), b]) % N_ROOTS
                          for b in range(CYCLE_BARS)) for r in range(R)]
            for minor in (False, True)}

    # --- roots only (the corpus scan, the training probe) -----------------

    def cycle_matches_roots(self, rel_roots) -> bool:
        """rel_roots: the cycle's 4 roots minus the key, mod 12. True if some
        progression, in either mode, has these roots."""
        t = tuple(int(r) % N_ROOTS for r in rel_roots)
        return any(t == p for ps in self.root_patterns.values() for p in ps)

    def allowed_roots(self, rel_played, bar: int, minor: bool | None = None) -> set[int]:
        """Roots (relative to the key) allowed at `bar` of a cycle whose
        earlier bars had roots rel_played. minor=None accepts either mode."""
        modes = (False, True) if minor is None else (minor,)
        out = set()
        for m in modes:
            pats = self.root_patterns[m]
            alive = [p for p in pats
                     if all(p[b] == int(x) % N_ROOTS for b, x in enumerate(rel_played))]
            for p in alive or pats:
                out.add(p[bar])
        return out

    # --- chords (the data builder's quality check, the evaluation) --------

    def cycle_rule(self, tonic: int, chords) -> int | None:
        """The progression a 4-bar cycle of chords plays on `tonic`, or None."""
        for r in range(len(self.rules)):
            if all(int(self.cadences[r, tonic, b]) == int(c) for b, c in enumerate(chords)):
                return r
        return None

    def allowed_chords(self, tonic: int, played, bar: int, match: str = 'root') -> set[int]:
        """Chords allowed at `bar` given the cycle's earlier chords. match='root'
        decides which progressions are still alive by the earlier bars' roots,
        as the v7 rule model does; the allowed chords are still exact triads."""
        alive = alive_rules(tonic, [int(c) for c in played], self.prog, self.real, match)
        return {int(self.cadences[r, tonic, bar]) for r in alive}


def rule_spans_v7(roots, min_span: int, rules: V7Rules | None = None):
    """Maximal spans as (start_bar, length_in_bars, key) in which EVERY
    4-bar cycle has the roots of one of the v7 progressions (any one, chosen
    per cycle), the key fixed by the span's first bar. Greedy and
    non-overlapping, like survey_mald.rule_spans, which this replaces."""
    rules = rules or V7Rules()
    out = []
    b, n = 0, len(roots)
    while b < n:
        key = roots[b]
        if key is None:
            b += 1
            continue
        i = 0
        while b + i + CYCLE_BARS <= n:
            cyc = roots[b + i:b + i + CYCLE_BARS]
            if any(r is None for r in cyc) or not rules.cycle_matches_roots(
                    [(r - key) % N_ROOTS for r in cyc]):
                break
            i += CYCLE_BARS
        if i >= min_span:
            out.append((b, i, key))
            b += i
        else:
            b += 1
    return out
