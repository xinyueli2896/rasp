"""Tests for the compiled rule set that tracks which progressions are alive.

Run: python -m models.test_rasp_compiled_rule_set
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.rasp_compiled_rule_set import RaspCompiledRuleSet, reference_next, N_POS
from models.rasp_compiled_progression_rule import RaspCompiledProgressionRule
from models.rasp_compiled_chord_rule import N_CHORDS
from models.chord_tracr_rule_model import CHORD_NAMES


def check(ok, good, msg):
    print(f"  [{'ok ' if good else 'FAIL'}] {msg}")
    return ok and good


def reference_stream(m, obs):
    """(B, T, 24) the rule's output at every position, in plain Python."""
    B, T = obs.shape
    spc = m.subbeats_per_chord
    out = torch.zeros(B, T, N_CHORDS)
    for b in range(B):
        if not (0 <= m.first_index < T):
            continue
        tonic = int(obs[b, m.first_index])
        for t in range(T):
            beat = t + m.input_shift
            tgt = beat + m.shift
            if beat < 0 or tgt < 0:
                continue
            cyc, tbar = (tgt // spc) // N_POS, (tgt // spc) % N_POS
            played = []
            for k in range(N_POS):                 # bars of the target's cycle
                db = (cyc * N_POS + k) * spc       # their downbeat beat
                if db > beat:
                    break
                played.append(int(obs[b, db - m.input_shift]))
            out[b, t] = reference_next(tonic, played, tbar, m.prog, m.real,
                                       m.rule_weights, m.match)
    return out


def main():
    ok = True
    torch.manual_seed(0)
    tonics = torch.arange(N_CHORDS)

    # 1. The compiled network equals the plain-Python rule, on streams that
    #    follow a progression, on streams that switch every cycle, and on noise.
    for ks, match in (('first', 'chord'), ('phase0', 'chord'), ('first', 'root')):
        for spc, ish in ((1, 0), (1, -1), (16, -1)):
            m = RaspCompiledRuleSet(subbeats_per_chord=spc, shift=1, input_shift=ish,
                                    key_select=ks, match=match)
            T = 12 * spc
            R = m.n_rules
            rid = torch.randint(0, R, (N_CHORDS,))
            follow = m.stream_for(tonics, rid, T, 'cpu')
            # a different progression in every cycle
            per_cycle = torch.randint(0, R, (N_CHORDS, 3))
            switch = torch.cat([m.stream_for(tonics, per_cycle[:, j], T, 'cpu')
                                [:, j * 4 * spc:(j + 1) * 4 * spc] for j in range(3)], 1)
            noise = follow.clone()
            flip = torch.rand(noise.shape) < 0.15
            noise[flip] = torch.randint(0, N_CHORDS, (int(flip.sum()),))
            noise[:, m.first_index] = tonics
            for name, s in (('follows one', follow), ('switches', switch), ('noisy', noise)):
                if ks == 'phase0' and name == 'noisy':
                    continue      # phase0 averages bar-0 slots; noise there blurs the tonic
                got, want = m(s), reference_stream(m, s)
                lo = max(0, m.first_index)
                err = float((got[:, lo:] - want[:, lo:]).abs().max())
                ok = check(ok, err < 1e-3, f'{ks:<6} {match:<5} spc={spc:<2} shift_in={ish:<2} '
                                           f'stream {name:<11}: network == rule, |diff| {err:.1e}')

    # 2. Spelled out, C major, one position per bar.
    m = RaspCompiledRuleSet(subbeats_per_chord=1, shift=1, input_shift=0)
    def dist(seq):
        out = m(torch.tensor([seq]))[0, -1]
        return {CHORD_NAMES[i]: round(float(v), 3) for i, v in enumerate(out) if v > 1e-4}
    for seq, want in (([0], {'F': 0.333, 'Dm': 0.333, 'Am': 0.333}),
                      ([0, 5], {'G': 1.0}),
                      ([0, 9 + 12], {'Dm': 1.0}),
                      ([0, 2 + 12], {'G': 1.0}),
                      ([0, 9 + 12, 2 + 12], {'G': 1.0}),
                      ([0, 9 + 12, 2 + 12, 7], {'C': 1.0}),
                      ([0, 9 + 12, 2 + 12, 7, 0], {'F': 0.333, 'Dm': 0.333, 'Am': 0.333}),
                      # F# fits no rule: fall back to the prior for bar 2
                      ([0, 6], {'G': 0.667, 'Dm': 0.333})):
        ok = check(ok, dist(seq) == want,
                   f"{' '.join(CHORD_NAMES[c] for c in seq):<14} -> {dist(seq)}")

    # 3. With the two original rules it is RaspCompiledProgressionRule
    #    (one position per bar; within a bar this model also knows the bar
    #    already played, which the per-bar mixture does not).
    for ish in (0, -1):
        a = RaspCompiledRuleSet(rules=('I-IV-V-I', 'I-ii-V-I'), subbeats_per_chord=1,
                                shift=1, input_shift=ish)
        b = RaspCompiledProgressionRule(subbeats_per_chord=1, shift=1, input_shift=ish)
        obs = torch.randint(0, N_CHORDS, (64, 16))
        err = float((a(obs)[:, 1:] - b(obs)[:, 1:]).abs().max())
        ok = check(ok, err < 1e-3, f'two rules, shift_in={ish}: equals the per-bar '
                                   f'mixture model, |diff| {err:.1e}')

    # 'root' matching ignores the third: C then Fm still means I-IV-V-I.
    mr = RaspCompiledRuleSet(subbeats_per_chord=1, shift=1, input_shift=0, match='root')
    out = mr(torch.tensor([[0, 5 + 12]]))[0, -1]
    ok = check(ok, int(out.argmax()) == 7 and abs(float(out.max()) - 1) < 1e-3,
               "match='root': C Fm -> G 1.0 (the rule is read from roots)")

    widths = {v: RaspCompiledRuleSet(view=v).rule_d_model for v in m.views}
    ok = check(ok, widths['chord_next'] == 24 and sum(p.numel() for p in m.parameters()) == 0,
               f'view widths {widths}, zero parameters')
    print('ALL OK' if ok else 'FAILURES')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
