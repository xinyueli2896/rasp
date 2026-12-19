"""Tests for the compiled two-progression rule.

Run: python -m models.test_rasp_compiled_progression_rule
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.rasp_compiled_progression_rule import (
    RaspCompiledProgressionRule, NUMERALS, build_cadences,
)
from models.rasp_compiled_chord_rule import RaspCompiledChordRule, N_CHORDS, CHORD_BASE
from models.chord_tracr_rule_model import CHORD_NAMES


def check(ok, good, msg):
    print(f"  [{'ok ' if good else 'FAIL'}] {msg}")
    return ok and good


def main():
    ok = True
    torch.manual_seed(0)
    tonics = torch.arange(N_CHORDS)

    # 1. Rule 0 is v6, on observed streams and on the analytic path.
    for pattern in ('harmonic', 'natural'):
        for ks in ('first', 'phase0'):
            for spc in (1, 16):
                kw = dict(subbeats_per_chord=spc, shift=1, input_shift=-1,
                          view='chord_next', key_select=ks, minor_pattern=pattern)
                m, ref = RaspCompiledProgressionRule(**kw), RaspCompiledChordRule(**kw)
                T = 8 * spc
                a = m.build_rule_hidden_analytic(tonics, T)
                b = ref.build_rule_hidden_analytic(tonics, T)
                obs = torch.randint(0, N_CHORDS, (16, T))
                c = m.rule_hidden(obs, torch.zeros(16, dtype=torch.long))
                d = ref.rule_hidden(obs)
                err = max(float((a - b).abs().max()), float((c - d).abs().max()))
                ok = check(ok, err < 1e-4,
                           f'{pattern:<8} {ks:<6} spc={spc:<2} rule 0 == v6, max |diff| {err:.1e}')

    # 2. Every rule's chord_next is its cadence, for every tonic, both modes.
    for ks in ('first', 'phase0'):
        for spc in (1, 16):
            m = RaspCompiledProgressionRule(subbeats_per_chord=spc, shift=1,
                                            input_shift=-1, key_select=ks)
            T = 8 * spc
            ph_next = m.phase_at(T, 'cpu', m.input_shift + m.shift)
            for r in range(m.n_rules):
                rid = torch.full((N_CHORDS,), r)
                rh = m.build_rule_hidden_analytic(tonics, T, rule_id=rid)
                want = m.cadences[r][tonics][:, ph_next]                # (24, T)
                got = rh.argmax(-1)
                peak = rh.max(-1).values
                good = bool((got[:, 1:] == want[:, 1:]).all()
                            and ((peak[:, 1:] - 1).abs() < 1e-3).all())
                ok = check(ok, good, f'{ks:<6} spc={spc:<2} rule {r} ({m.rules[r]}) '
                                     'chord_next is the cadence, one-hot')

    # 3. The cadences, spelled out.
    cad = build_cadences()
    spell = lambda r, c: ' '.join(CHORD_NAMES[int(x)] for x in cad[r, c])
    for r, c, want in [(0, 0, 'C F G C'), (1, 0, 'C Dm G C'),
                       (0, 21, 'Am Dm E Am'), (1, 21, 'Am Bm E Am'),
                       (1, 6, 'F# G#m C# F#')]:
        ok = check(ok, spell(r, c) == want, f'rule {r} on {CHORD_NAMES[c]}: {spell(r, c)}')

    # 4. Swapping the rule token changes only the bar-1 predictions.
    m = RaspCompiledProgressionRule(subbeats_per_chord=16, shift=1, input_shift=-1)
    T = 128
    a = m.build_rule_hidden_analytic(tonics, T, rule_id=torch.zeros(24, dtype=torch.long))
    b = m.build_rule_hidden_analytic(tonics, T, rule_id=torch.ones(24, dtype=torch.long))
    diff = (a - b).abs().amax(dim=(0, 2)) > 1e-4
    ph_next = m.phase_at(T, 'cpu', m.input_shift + m.shift)
    expect = ph_next == 1
    expect[0] = False
    ok = check(ok, bool((diff == expect).all()),
               f'rule swap moves {int(diff.sum())}/{T} positions, all of them bar 1')

    # On the OBSERVED path the swap works through the rule token alone: same
    # chords in, only the rule id changed.
    obs = m.implied_stream(tonics, torch.zeros(24, dtype=torch.long), T, 'cpu')
    obs_s = torch.zeros_like(obs)
    obs_s[:, 1:] = obs[:, :-1]
    h1 = m.rule_hidden(obs_s, torch.ones(24, dtype=torch.long))
    want = m.cadences[1][tonics][:, ph_next]
    ok = check(ok, bool((h1.argmax(-1)[:, 1:] == want[:, 1:]).all()),
               'observed I-IV-V-I stream + rule token 1 -> predicts I-ii-V-I')

    # 5. Numeral view and interface.
    mv = RaspCompiledProgressionRule(view='key_numeral', subbeats_per_chord=1,
                                     shift=1, input_shift=-1)
    rh = mv.build_rule_hidden_analytic(torch.tensor([0]), 8,
                                       rule_id=torch.tensor([1]))
    nums = ''.join(NUMERALS[int(i)] + ' ' for i in rh[0, 1:, N_CHORDS:].argmax(-1))
    ok = check(ok, nums.split() == ['ii', 'V', 'I', 'I', 'ii', 'V', 'I'],
               f'numeral view, rule 1: {nums.strip()}')
    widths = {v: RaspCompiledProgressionRule(view=v).rule_d_model for v in m.views}
    ok = check(ok, widths['chord_next'] == 24 and m.d_model == 89
               and sum(p.numel() for p in m.parameters()) == 0,
               f'd_model {m.d_model}, view widths {widths}, zero parameters')
    print('ALL OK' if ok else 'FAILURES')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
