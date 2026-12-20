"""Tests for the compiled two-progression rule (no rule input, 50/50 at bar 1).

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
from models.rasp_compiled_chord_rule import RaspCompiledChordRule, N_CHORDS
from models.chord_tracr_rule_model import CHORD_NAMES


def check(ok, good, msg):
    print(f"  [{'ok ' if good else 'FAIL'}] {msg}")
    return ok and good


def onehot(idx):
    return torch.nn.functional.one_hot(idx, N_CHORDS).float()


def main():
    ok = True
    torch.manual_seed(0)
    tonics = torch.arange(N_CHORDS)

    # 1. With all weight on I-IV-V-I it is v6, observed and analytic paths.
    for pattern in ('harmonic', 'natural'):
        for ks in ('first', 'phase0'):
            for spc in (1, 16):
                kw = dict(subbeats_per_chord=spc, shift=1, input_shift=-1,
                          view='chord_next', key_select=ks, minor_pattern=pattern)
                m = RaspCompiledProgressionRule(rule_weights=(1.0, 0.0), **kw)
                ref = RaspCompiledChordRule(**kw)
                T = 8 * spc
                obs = torch.randint(0, N_CHORDS, (16, T))
                err = max(float((m.build_rule_hidden_analytic(tonics, T)
                                 - ref.build_rule_hidden_analytic(tonics, T)).abs().max()),
                          float((m.rule_hidden(obs) - ref.rule_hidden(obs)).abs().max()))
                ok = check(ok, err < 1e-4, f'{pattern:<8} {ks:<6} spc={spc:<2} '
                                           f'weights (1,0) == v6, max |diff| {err:.1e}')

    # 2. Default (0.5, 0.5): output is the average of the two cadences.
    cad = build_cadences()
    for ks in ('first', 'phase0'):
        for spc in (1, 16):
            m = RaspCompiledProgressionRule(subbeats_per_chord=spc, shift=1,
                                            input_shift=-1, key_select=ks)
            T = 8 * spc
            ph = m.phase_at(T, 'cpu', m.input_shift + m.shift)
            want = 0.5 * (onehot(cad[0][tonics][:, ph]) + onehot(cad[1][tonics][:, ph]))
            for name, stream_rule in (('I-IV-V-I', 0), ('I-ii-V-I', 1)):
                obs = m.implied_stream(tonics, T, 'cpu', torch.full((24,), stream_rule))
                obs_s = torch.zeros_like(obs)
                obs_s[:, 1:] = obs[:, :-1]
                got = m.rule_hidden(obs_s)
                err = float((got[:, 1:] - want[:, 1:]).abs().max())
                ok = check(ok, err < 1e-3, f'{ks:<6} spc={spc:<2} stream plays {name}: '
                                           f'output = 0.5 IV + 0.5 ii mix, |diff| {err:.1e}')

    # 3. Spelled out for C major and A minor, one position per bar.
    m = RaspCompiledProgressionRule(subbeats_per_chord=1, shift=1, input_shift=0)
    for tonic in (0, 21):
        out = m(torch.tensor([[tonic]]))[0, 0]
        dist = {CHORD_NAMES[i]: round(float(v), 3) for i, v in enumerate(out) if v > 1e-6}
        want = {'C': {'F': 0.5, 'Dm': 0.5}, 'Am': {'Dm': 0.5, 'Bm': 0.5}}[CHORD_NAMES[tonic]]
        ok = check(ok, dist == want, f'start {CHORD_NAMES[tonic]}: next = {dist}')
    out = m(torch.tensor([[0, 5, 0]]))[0, 1]     # after bar 1, predicting bar 2
    ok = check(ok, int(out.argmax()) == 7 and abs(float(out.max()) - 1) < 1e-3,
               'bar 2 after C: G at 1.0')

    # 4. Numeral view and interface.
    mv = RaspCompiledProgressionRule(view='key_numeral', subbeats_per_chord=1,
                                     shift=1, input_shift=0)
    num = mv(torch.tensor([[0]]), return_hidden=True)[1][0, 0, mv.NUM_BASE:mv.NUM_BASE + 4]
    ok = check(ok, {NUMERALS[i]: round(float(v), 3) for i, v in enumerate(num) if v > 0}
               == {'ii': 0.5, 'IV': 0.5}, 'numeral block at bar 1: ii 0.5, IV 0.5')
    widths = {v: RaspCompiledProgressionRule(view=v).rule_d_model for v in m.views}
    ok = check(ok, widths['chord_next'] == 24 and m.d_model == 87
               and sum(p.numel() for p in m.parameters()) == 0,
               f'd_model {m.d_model}, view widths {widths}, zero parameters')
    print('ALL OK' if ok else 'FAILURES')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
