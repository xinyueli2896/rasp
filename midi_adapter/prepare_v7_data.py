"""
Build the v7 dataset: spans whose every 4-bar cycle plays one of the three v7
progressions on the span's tonic chord (midi_adapter/v7_rules.py):

    I-IV-V-I      I-ii-V-I      I-vi-ii-V        (chosen anew each cycle)

v6 (prepare_v6_data) kept spans matching ONE cadence. v7 reads a stage that
prepare_v4_data scanned with --rule v7 --tracks chordal, whose spans already
have, per cycle, the ROOTS of one of the progressions. This checks the chords:

    tonic chord  = (root of bar 0's downbeat bass, quality of bar 0's third)
    each cycle   = the progression whose four chords (root + third) it plays
                   on that tonic, or the span is cut before it

Roots come from slot 0 of each bar's downbeat, qualities from the bar's third
with slot 0 excluded -- the definition v6's builder, the adapter and the
scorer all use. A span cut short stays if it still has --min_bars.

    python -m midi_adapter.prepare_v7_data \\
        --stage $WORK/stage_chordal_v7 --out_prefix $WORK/data/v7_chordal \\
        --hold_out F# D#m G# Fm

Outputs, per split (finetune / unseen / all), v6's layout plus:
    <prefix>_<split>.cycle_rules.pt   progression id of every cycle, songs
                                      concatenated in order (int8); a song
                                      of L subbeats has L / 64 cycles
    <prefix>.manifest.json            adds cycles per progression, per split
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

import numpy as np
import torch

from midi_adapter.prepare_v4_data import (
    BAR_SUBBEATS, MAX_POLYPHONY, stage_get, stage_done, transpose,
)
from midi_adapter.census_v6_quality import MAJ, MIN, AMB, NONE
from midi_adapter.prepare_v6_data import bar_quality, write_split, QUAL_OF
from midi_adapter.v7_rules import V7Rules, CYCLE_BARS
from models.chord_tracr_rule_model import (
    CHORD_NAMES, N_CHORDS, chord_index, chord_root, chord_is_minor,
)


def bar_reads(data: np.ndarray, bar_len: int, max_polyphony: int,
              exclude_bass: bool, margin: float):
    """Per bar: (root from slot 0 of the downbeat or None, quality symbol)."""
    d = data.reshape(-1, max_polyphony, 4)
    out = []
    for b in range(len(d) // bar_len):
        step = d[b * bar_len]
        if int(step[0, 1]) == 255 or int(step[0, 0]) >= 127:
            out.append((None, NONE))
            continue
        root = int(step[0, 1]) % 12
        q = bar_quality(data[b * bar_len:(b + 1) * bar_len], root,
                        max_polyphony, bar_len, exclude_bass, margin)
        out.append((root, q))
    return out


def cycle_progression(rules: V7Rules, tonic: int, bars, allow_unvoiced: bool):
    """The progression id one cycle of (root, quality) bars plays, or None."""
    for r in range(len(rules.rules)):
        good = True
        for b, (root, q) in enumerate(bars):
            want = int(rules.cadences[r, tonic, b])
            if root != chord_root(want):
                good = False
                break
            if q in QUAL_OF:
                if QUAL_OF[q] != chord_is_minor(want):
                    good = False
                    break
            elif not allow_unvoiced:
                good = False
                break
        if good:
            return r
    return None


def span_v7(song: dict, rules: V7Rules, *, bar_len: int, max_polyphony: int,
            exclude_bass: bool, margin: float, allow_unvoiced: bool, min_bars: int):
    """(tonic, cycle progression ids, kept bars) or (None, reason)."""
    reads = bar_reads(song['data'].numpy(), bar_len, max_polyphony, exclude_bass, margin)
    root0, q0 = reads[0]
    if root0 is None or q0 not in QUAL_OF:
        return None, 'bar0_unreadable'
    tonic = chord_index(root0, QUAL_OF[q0])
    cyc_rules = []
    for c in range(0, len(reads) - CYCLE_BARS + 1, CYCLE_BARS):
        r = cycle_progression(rules, tonic, reads[c:c + CYCLE_BARS], allow_unvoiced)
        if r is None:
            break
        cyc_rules.append(r)
    n_bars = len(cyc_rules) * CYCLE_BARS
    if n_bars < min_bars:
        return None, ('cycle_mismatch' if cyc_rules else 'first_cycle_mismatch')
    return (tonic, cyc_rules, n_bars), None


def check_invariants(songs, rules: V7Rules, bar_len, max_polyphony, *, exclude_bass,
                     margin) -> bool:
    """All three must read 1.000: the tonic chord is readable from bar 0, every
    cycle plays its labelled progression, and every song is whole cycles."""
    tonic_ok = cyc_ok = cyc_n = whole = 0
    for s in songs:
        reads = bar_reads(s['data'].numpy(), bar_len, max_polyphony, exclude_bass, margin)
        r0, q0 = reads[0]
        if r0 is not None and q0 in QUAL_OF and chord_index(r0, QUAL_OF[q0]) == s['tonic']:
            tonic_ok += 1
        for j, r in enumerate(s['cycle_rules']):
            cyc_n += 1
            bars = reads[j * CYCLE_BARS:(j + 1) * CYCLE_BARS]
            if all(root == chord_root(int(rules.cadences[r, s['tonic'], b])) and q in QUAL_OF
                   and QUAL_OF[q] == chord_is_minor(int(rules.cadences[r, s['tonic'], b]))
                   for b, (root, q) in enumerate(bars)):
                cyc_ok += 1
        if len(s['data']) == len(s['cycle_rules']) * CYCLE_BARS * bar_len:
            whole += 1
    n = max(len(songs), 1)
    print('\ninvariants (all three must be 1.000):')
    print(f'  tonic CHORD readable from bar 0     : {tonic_ok / n:.3f}  ({tonic_ok}/{len(songs)})')
    print(f'  every cycle plays its progression   : {cyc_ok / max(cyc_n, 1):.3f}  ({cyc_ok}/{cyc_n})')
    print(f'  length is whole labelled cycles     : {whole / n:.3f}  ({whole}/{len(songs)})')
    return tonic_ok == len(songs) and cyc_ok == cyc_n and whole == len(songs)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    p.add_argument('--stage', required=True,
                   help='a chordal stage scanned by prepare_v4_data --rule v7')
    p.add_argument('--out_prefix', required=True)
    p.add_argument('--hold_out', nargs='*', default=['F#', 'D#m', 'G#', 'Fm'],
                   help='tonic CHORDS held out of finetuning (F# major, F#m minor)')
    p.add_argument('--min_bars', type=int, default=8)
    p.add_argument('--bar_subbeats', type=int, default=BAR_SUBBEATS)
    p.add_argument('--max_polyphony', type=int, default=MAX_POLYPHONY)
    p.add_argument('--minor_pattern', default='harmonic', choices=['harmonic', 'natural'])
    p.add_argument('--margin', type=float, default=0.25)
    p.add_argument('--include_bass', action='store_true')
    p.add_argument('--allow_unvoiced', action='store_true',
                   help='accept a bar that voices no third if its root fits')
    p.add_argument('--balance', type=int, default=0,
                   help='transpose spans so each NON-held-out tonic chord has at '
                        'least this many; never into a held-out chord')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    mark = os.path.join(args.stage, 'rule.txt')
    if not os.path.exists(mark) or open(mark).read().strip() != 'v7':
        sys.exit(f'{args.stage} was not scanned with prepare_v4_data --rule v7')
    bad = [h for h in args.hold_out if h not in CHORD_NAMES]
    if bad:
        sys.exit(f'unknown chord name(s) {bad}; expected e.g. F# or F#m')
    held = {CHORD_NAMES.index(h) for h in args.hold_out}
    rules = V7Rules(minor_pattern=args.minor_pattern)
    bar_len = args.bar_subbeats
    kw = dict(bar_len=bar_len, max_polyphony=args.max_polyphony,
              exclude_bass=not args.include_bass, margin=args.margin)

    songs, _, _ = stage_get(args.stage)
    songs = [s for s in songs if s['n_bars'] >= args.min_bars]
    print(f'{len(songs)} staged spans of >= {args.min_bars} bars, from '
          f'{len(stage_done(args.stage))} files scanned')
    print(f'progressions: {", ".join(rules.rules)}; {args.minor_pattern} minor; '
          f'held out {" ".join(CHORD_NAMES[c] for c in sorted(held))}')

    kept, why = [], collections.Counter()
    for s in songs:
        res, reason = span_v7(s, rules, allow_unvoiced=args.allow_unvoiced,
                              min_bars=args.min_bars, **kw)
        if res is None:
            why[reason] += 1
            continue
        tonic, cyc_rules, n_bars = res
        why['kept' if n_bars == s['n_bars'] else 'kept_cut'] += 1
        kept.append({**s, 'data': s['data'][:n_bars * bar_len].clone(), 'n_bars': n_bars,
                     'tonic': tonic, 'cycle_rules': cyc_rules, 'shift': 0})
    print('\nspans by outcome:')
    for k, v in why.most_common():
        print(f'  {k:22s} {v:6d}  {v / max(len(songs), 1):.3f}')
    if not kept:
        sys.exit('nothing matched')

    by_chord = collections.defaultdict(list)
    for s in kept:
        by_chord[s['tonic']].append(s)

    if args.balance:
        rng = np.random.default_rng(args.seed)
        donors = sorted(by_chord, key=lambda c: -len(by_chord[c]))
        for c in range(N_CHORDS):
            if c in held:
                continue
            pool = [d for d in donors if d not in held
                    and chord_is_minor(d) == chord_is_minor(c) and len(by_chord[d]) > args.balance]
            while len(by_chord[c]) < args.balance and pool:
                d = pool[int(rng.integers(len(pool)))]
                src = by_chord[d][int(rng.integers(len(by_chord[d])))]
                if src.get('shift'):
                    continue
                semi = (chord_root(c) - chord_root(d)) % 12
                semi = semi - 12 if semi > 6 else semi
                moved = transpose(src['data'], semi, args.max_polyphony)
                if moved is None:
                    pool.remove(d)
                    continue
                by_chord[c].append({**src, 'data': moved, 'tonic': c, 'shift': semi})

    print('\nper tonic chord (spans):')
    for mino in (False, True):
        row = [f'{CHORD_NAMES[chord_index(r, mino)]:>4}'
               f'{"*" if chord_index(r, mino) in held else " "}'
               f'{len(by_chord[chord_index(r, mino)]):>5}' for r in range(12)]
        print('  ' + '  '.join(row[:6]) + '\n  ' + '  '.join(row[6:]))
    print('  * held out')

    all_songs = [s for c in range(N_CHORDS) for s in by_chord[c]]
    ok = check_invariants(all_songs, rules, bar_len, args.max_polyphony, **{
        k: kw[k] for k in ('exclude_bass', 'margin')})
    if not ok:
        print('  !! an invariant failed -- do not train on this')

    splits = {'unseen': sorted(held),
              'finetune': [c for c in range(N_CHORDS) if c not in held],
              'all': list(range(N_CHORDS))}
    print('\nwriting:')
    os.makedirs(os.path.dirname(args.out_prefix) or '.', exist_ok=True)
    counts, cyc_counts = {}, {}
    for split, chords in splits.items():
        sel = [s for c in chords for s in by_chord[c]]
        sel.sort(key=lambda s: (s['tonic'], s['path'], s['start_bar']))
        counts[split] = write_split(args.out_prefix, split, sel)
        if sel:
            flat = [r for s in sel for r in s['cycle_rules']]
            torch.save(torch.tensor(flat, dtype=torch.int8),
                       f'{args.out_prefix}_{split}.cycle_rules.pt')
            cyc_counts[split] = {rules.rules[r]: flat.count(r) for r in range(len(rules.rules))}
            print(f'             cycles per progression: {cyc_counts[split]}')

    manifest = {
        'rule': 'v7 progression set', 'progressions': list(rules.rules),
        'minor_pattern': args.minor_pattern, 'vocab': N_CHORDS,
        'bar_subbeats': bar_len, 'cycle_subbeats': bar_len * CYCLE_BARS,
        'min_bars': args.min_bars, 'balance': args.balance,
        'allow_unvoiced': args.allow_unvoiced,
        'held_out': [CHORD_NAMES[c] for c in sorted(held)],
        'splits': {k: {'chords': [CHORD_NAMES[c] for c in v], 'songs': counts[k],
                       'cycles': cyc_counts.get(k, {})} for k, v in splits.items()},
        'outcomes': dict(why),
        'per_chord': {CHORD_NAMES[c]: len(by_chord[c]) for c in range(N_CHORDS)},
        'invariants_ok': bool(ok),
        'songs': [{k: v for k, v in s.items() if k != 'data'} for s in all_songs],
    }
    with open(f'{args.out_prefix}.manifest.json', 'w') as f:
        json.dump(manifest, f, indent=1)
    print(f'\nmanifest -> {args.out_prefix}.manifest.json')


if __name__ == '__main__':
    main()
