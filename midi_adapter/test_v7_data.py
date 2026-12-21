"""End-to-end test of the v7 data path on synthetic songs, no corpus needed.

Builds songs whose cycles play random v7 progressions (generate_v6_patterns'
renderer, one cycle at a time), plus songs that break the rule part-way, puts
them in a fake --rule v7 stage, runs prepare_v7_data, and checks what it kept.
Also checks the corpus-scan span finder on root sequences.

Run: python -m midi_adapter.test_v7_data
"""
from __future__ import annotations

import os
import random
import subprocess
import sys
import tempfile

import torch

from midi_adapter.generate_v6_patterns import make_song, BAR
from midi_adapter.prepare_v4_data import stage_put
from midi_adapter.v7_rules import V7Rules, rule_spans_v7
from models.chord_tracr_rule_model import N_CHORDS, chord_index


def check(ok, good, msg):
    print(f"  [{'ok ' if good else 'FAIL'}] {msg}")
    return ok and good


def song(rules, tonic, cyc, rng, bad_at=None):
    parts = []
    for j, r in enumerate(cyc):
        cad = rules.cadences[r].clone()
        if j == bad_at:                       # bar 2 a semitone off: no progression
            cad[tonic, 2] = chord_index((int(cad[tonic, 2]) + 1) % 12, False)
        parts.append(make_song(tonic, 'quarter-arp', 4, cad, rng))
    return torch.cat(parts, 0)


def main():
    ok = True
    rules = V7Rules()
    rng = random.Random(0)

    # 1. span finder on roots (C major: IV=5 ii=2 vi=9; minor VI=8)
    roots = [0, 5, 7, 0,  0, 9, 2, 7,  0, 2, 7, 0,  0, 8, 2, 7,  0, 4, 7, 0]
    ok = check(ok, rule_spans_v7(roots, 8) == [(0, 16, 0)],
               f'roots: 4 good cycles then a bad one -> {rule_spans_v7(roots, 8)}')
    ok = check(ok, rule_spans_v7([None, 7, 0, 2, 7, 7, 4, 9, 2, 0], 8) == [(1, 8, 7)],
               'roots: span starts on the first usable bar, key from it')

    # 2. prepare_v7_data on a fake stage
    with tempfile.TemporaryDirectory() as tmp:
        stage = os.path.join(tmp, 'stage')
        spans, truth = [], []
        for i in range(120):
            tonic = rng.randrange(N_CHORDS)
            cyc = [rng.randrange(3) for _ in range(4)]
            bad = [None, None, 3, 0][i % 4]       # 1 in 4 cut, 1 in 4 dropped
            spans.append({'data': song(rules, tonic, cyc, rng, bad), 'key': tonic % 12,
                          'n_bars': 16, 'start_bar': 0, 'start_subbeat': 0,
                          'path': f'song{i:03d}.mid'})
            truth.append((tonic, cyc if bad is None else cyc[:bad] if bad else None))
        stage_put(stage, [s['path'] for s in spans], spans,
                  __import__('collections').Counter(), __import__('collections').Counter())
        open(os.path.join(stage, 'rule.txt'), 'w').write('v7\n')
        prefix = os.path.join(tmp, 'v7')
        r = subprocess.run([sys.executable, '-m', 'midi_adapter.prepare_v7_data',
                            '--stage', stage, '--out_prefix', prefix, '--min_bars', '8'],
                           capture_output=True, text=True)
        print('\n'.join('      ' + l for l in r.stdout.splitlines()[-12:]))
        ok = check(ok, r.returncode == 0 and 'an invariant failed' not in r.stdout,
                   'prepare_v7_data ran, invariants hold')
        want = [t for t in truth if t[1] and len(t[1]) * 4 >= 8]
        lengths = torch.load(prefix + '_all.length.pt')
        cyc = torch.load(prefix + '_all.cycle_rules.pt').tolist()
        chords = torch.load(prefix + '_all.chords.pt').tolist()
        got = sorted(zip(chords, [int(L) // (4 * BAR) for L in lengths]))
        ok = check(ok, got == sorted((t, len(c)) for t, c in want),
                   f'{len(want)} of 120 songs kept, cut at the first bad cycle')
        ok = check(ok, sorted(cyc) == sorted(r for _, c in want for r in c),
                   'cycle progression labels match what was rendered')
    print('ALL OK' if ok else 'FAILURES')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
