"""Tests for the factored rule model, the chord library and the maqam rule.

Run: python -m models.test_factored_rule
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.chord_tracr_rule_model import N_CHORDS, CHORD_NAMES
from models.rasp_compiled_chord_rule import RaspCompiledChordRule
from models.rule_library import RULES, RULE_NAMES, build_chord_library_rule, realise
from models.maqam_rule import (
    MAQAM_NAMES, N_PC, build_maqam_rule, jins_pcs, jins_token, maqam_scale, seyir,
)


def check(name: str, good: bool, detail: str = '') -> bool:
    print(f"  [{'ok ' if good else 'FAIL'}] {name} {detail}")
    return good


def test_v6_equivalence() -> bool:
    """Rule 'authentic' (harmonic) and 'authentic_natural' reproduce v6 exactly."""
    ok = True
    tonics = torch.arange(N_CHORDS)
    lib = None
    for rule, pattern in (('authentic', 'harmonic'), ('authentic_natural', 'natural')):
        for spc in (1, 16):
            lib = build_chord_library_rule(subbeats_per_chord=spc, shift=1, input_shift=-1)
            v6 = RaspCompiledChordRule(subbeats_per_chord=spc, shift=1, input_shift=-1,
                                       view='chord_next', key_select='first',
                                       minor_pattern=pattern)
            T = 8 * spc
            rid = lib.rule_names.index(rule)
            a = lib.build_rule_hidden_analytic(tonics, T, rule_id=rid)
            b = v6.build_rule_hidden_analytic(tonics, T)
            err = float((a - b).abs().max())
            ok &= check(f'{rule:<18} spc={spc:<2} equals v6', err < 1e-4, f'max|diff| {err:.1e}')
    return ok


def test_every_rule_from_tables() -> bool:
    """The compiled forward pass on each rule's own stream gives the table."""
    ok = True
    m = build_chord_library_rule(subbeats_per_chord=1, shift=1, input_shift=0)
    tonics = torch.arange(N_CHORDS)
    for rid, rule in enumerate(m.rule_names):
        L = len(RULES[rule])
        T = 2 * 24
        stream = m.implied_stream(tonics, T, tonics.device, rule_id=rid)
        out = m(stream, rule_id=rid).argmax(-1)                       # next chord
        want = torch.tensor([[realise(c, RULES[rule][(t + 1) % L]) for t in range(T)]
                             for c in range(N_CHORDS)])
        ok &= check(f'{rule:<18} next chord matches table', bool((out == want).all()))
    return ok


def test_swap_and_batch() -> bool:
    """Per-example rule ids; changing only the rule id changes the output."""
    m = build_chord_library_rule(subbeats_per_chord=1, shift=1, input_shift=0)
    C = 0                                                             # C major
    stream = torch.full((2, 8), C)
    rid = torch.tensor([m.rule_names.index('authentic'), m.rule_names.index('axis')])
    out = m(stream, rule_id=rid).argmax(-1)
    names = [[CHORD_NAMES[i] for i in row.tolist()] for row in out]
    ok = check('authentic over C', names[0][:4] == ['F', 'G', 'C', 'C'], str(names[0][:4]))
    ok &= check('axis over C', names[1][:4] == ['G', 'Am', 'F', 'C'], str(names[1][:4]))
    ok &= check('no parameters', len(list(m.parameters())) == 0)
    return ok


def test_held_out_subset() -> bool:
    """A library compiled without a rule has no step that rule needs only."""
    m = build_chord_library_rule(rules=['authentic', 'axis'])
    return check('subset compiles', m.n_rules == 2, f'steps={m.step_names}')


def test_maqam() -> bool:
    ok = True
    m = build_maqam_rule(subbeats_per_chord=1, shift=1, input_shift=0)
    tonics = torch.arange(N_PC)
    T = 8
    for rid, maq in enumerate(m.rule_names):
        stream = m.implied_stream(tonics, T, tonics.device, rule_id=rid)
        h = m.rule_hidden(stream, view='full', rule_id=rid)
        jn = m.rule_hidden(stream, view='jins_next', rule_id=rid).argmax(-1)
        fo = m.rule_hidden(stream, view='focus_next', rule_id=rid).argmax(-1)
        pcs = m.rule_hidden(stream, view='jins_pcs', rule_id=rid)
        good = True
        for t0 in range(N_PC):
            for t in range(T):
                j, r, f = seyir(maq)[(t + 1) % 4]
                good &= int(jn[t0, t]) == jins_token(j, t0 + r)
                good &= int(fo[t0, t]) == (t0 + f) % N_PC
                want = torch.zeros(N_PC); want[jins_pcs(j, t0 + r)] = 1
                good &= bool(torch.allclose(pcs[t0, t], want))
                good &= set(jins_pcs(j, t0 + r)) <= set(maqam_scale(maq, t0))
        ok &= check(f'maqam {maq:<9} seyir matches tables', good)
    # Hijaz on D: lower jins D Eb F# G; ghammaz G; upper Nahawand on G.
    rid = m.rule_names.index('hijaz')
    out = m.rule_hidden(torch.full((1, 4), 2), view='focus_next', rule_id=rid).argmax(-1)
    ok &= check('hijaz on D focus path', out[0].tolist() == [7, 7, 2, 2], str(out[0].tolist()))
    return ok


def main():
    ok = True
    for t in (test_v6_equivalence, test_every_rule_from_tables, test_swap_and_batch,
              test_held_out_subset, test_maqam):
        print(t.__name__)
        ok &= t()
    print('ALL OK' if ok else 'SOME TESTS FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
