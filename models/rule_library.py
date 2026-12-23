"""
A library of chord progressions for the factored rule model.

Each rule is a cycle of bars; each bar names one numeral for a major tonic
and one for a minor tonic, so v6's mode-dependent cadence

    major  I  IV V I        minor (harmonic)  i  iv V i

is a single rule. The compiled program sees a bar as an abstract STEP: the
(major numeral, minor numeral) pair. MLP 1 maps (rule, phase) -> step and MLP 2
realises (tonic chord, step) -> chord, choosing the major or minor numeral by
the tonic chord's quality. Rules never mention keys; the realisation never
mentions rules.

Every rule starts on the tonic, because the attention head reads the tonic
chord off the first bar, as in v6.

The output alphabet is v6's 24 triads, so every numeral here is a major or
minor triad (no diminished ii in minor: the ii-V-I rule uses iv-V-i there).

Usage:

    from models.rule_library import build_chord_library_rule, RULE_NAMES
    m = build_chord_library_rule(rules=['authentic', 'axis', 'blues12'], ...)
    h = m.build_rule_hidden_analytic(tonic_chords, T, rule_id=rule_ids)
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.chord_tracr_rule_model import N_CHORDS, N_ROOTS, chord_index
from models.factored_rule import FactoredCompiledRule, Realisation

# numeral -> (root offset in semitones, minor?)
NUMERALS: dict[str, tuple[int, bool]] = {
    'I': (0, False), 'i': (0, True),
    'ii': (2, True),
    'III': (3, False), 'iii': (4, True),
    'IV': (5, False), 'iv': (5, True),
    'V': (7, False), 'v': (7, True),
    'bVI': (8, False), 'VI': (8, False), 'vi': (9, True),
    'bVII': (10, False), 'VII': (10, False),
}

# name -> list of (numeral over a major tonic, numeral over a minor tonic)
RULES: dict[str, list[tuple[str, str]]] = {
    # v6: I-IV-V-I / i-iv-V-i (harmonic minor: major V)
    'authentic':         [('I', 'i'), ('IV', 'iv'), ('V', 'V'), ('I', 'i')],
    # the same with a natural-minor v
    'authentic_natural': [('I', 'i'), ('IV', 'iv'), ('V', 'v'), ('I', 'i')],
    # pop "axis" I-V-vi-IV / i-v-VI-iv
    'axis':              [('I', 'i'), ('V', 'v'), ('vi', 'VI'), ('IV', 'iv')],
    # doo-wop I-vi-IV-V / i-VI-iv-V
    'doowop':            [('I', 'i'), ('vi', 'VI'), ('IV', 'iv'), ('V', 'V')],
    # I-I-ii-V / i-i-iv-V: ii-V-I written to start on the tonic
    'ii_V_I':            [('I', 'i'), ('I', 'i'), ('ii', 'iv'), ('V', 'V')],
    # Andalusian i-VII-VI-V; over a major tonic the borrowed I-bVII-bVI-V
    'andalusian':        [('I', 'i'), ('bVII', 'VII'), ('bVI', 'VI'), ('V', 'V')],
    # Pachelbel, 8 bars
    'pachelbel':         [('I', 'i'), ('V', 'v'), ('vi', 'VI'), ('iii', 'III'),
                          ('IV', 'iv'), ('I', 'i'), ('IV', 'iv'), ('V', 'V')],
    # 12-bar blues, triads only
    'blues12':           [('I', 'i')] * 4 + [('IV', 'iv')] * 2 + [('I', 'i')] * 2 +
                         [('V', 'v'), ('IV', 'iv'), ('I', 'i'), ('I', 'i')],
}
RULE_NAMES = list(RULES)
PERIOD = 24          # 4, 8 and 12 all divide it


def realise(tonic_chord: int, step: tuple[str, str]) -> int:
    """Chord index for a step over a tonic chord (0..23)."""
    root, minor = tonic_chord % N_ROOTS, tonic_chord >= N_ROOTS
    off, q = NUMERALS[step[1] if minor else step[0]]
    return chord_index((root + off) % N_ROOTS, q)


def build_chord_library_rule(rules: list[str] | None = None, period: int = PERIOD,
                             **kwargs) -> FactoredCompiledRule:
    """Compile the named rules (default: all) into one factored rule model.

    kwargs go to FactoredCompiledRule (subbeats_per_chord, shift,
    input_shift, view, ...). Rule ids are positions in `rules`. Views:
    'chord_next' (24, v6's), 'step' (the numeral pair), 'computed', 'full'.
    """
    rules = list(rules or RULE_NAMES)
    for r in rules:
        if r not in RULES:
            raise ValueError(f'unknown rule {r!r}; choose from {RULE_NAMES}')
        if RULES[r][0] != ('I', 'i'):
            # the attention head reads the tonic off the first bar
            raise ValueError(f'rule {r!r} must start on the tonic')
        if period % len(RULES[r]):
            raise ValueError(f'rule {r!r} has length {len(RULES[r])}, '
                             f'which does not divide period {period}')
    steps = sorted({s for r in rules for s in RULES[r]})
    step_id = {s: i for i, s in enumerate(steps)}

    prog = torch.tensor([[step_id[RULES[r][p % len(RULES[r])]] for p in range(period)]
                         for r in rules])
    table = [[[realise(c, s)] for s in steps] for c in range(N_CHORDS)]
    implied = torch.tensor([[[realise(c, RULES[r][p % len(RULES[r])]) for p in range(period)]
                             for c in range(N_CHORDS)] for r in rules])

    kwargs.setdefault('view', 'chord_next')
    m = FactoredCompiledRule(
        n_tokens=N_CHORDS, prog=prog, n_steps=len(steps),
        realisations=[Realisation('chord_next', N_CHORDS, table)],
        implied_tokens=implied, **kwargs)
    m.rule_names = rules
    m.step_names = [f'{a}|{b}' for a, b in steps]
    return m
