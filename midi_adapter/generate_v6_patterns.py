"""
Synthetic v6 data for the bass-PATTERN generalization test.

v6 asks whether a model trained on some tonic chords follows the chord cadence
on tonic chords it never trained on. This asks the same question along a
different axis: the rule and the 24 tonic chords stay fixed, and what is held
out is how the bass PLAYS each bar. Training sees songs in X bass patterns;
evaluation prompts with those X and with patterns it has never seen.

The v6 corpus data cannot carry this test -- real bass lines have no clean
notion of "the pattern" -- so the songs are generated, in exactly the layout
prepare_v6_data writes, so every downstream tool (train_cp_yinyang, the
in-training probes, v6_eval, shift_aug) reads them unchanged:

    16 subbeats a bar, 16 polyphony slots, raw (program, pitch, dur, vel)
    the bass in slot 0 of every step it sounds on, so the scorer and the
        adapter read the bar's root from slot 0 of the downbeat
    a sustained triad (piano) on every downbeat, so the bar's QUALITY is
        readable from its third with slot 0 excluded, as everywhere in v6
    bar b plays CADENCE[tonic][b % 4], the harmonic-minor chord cadence of
        models/chord_tracr_rule_model.py -- the same rule v6 trains on
    every song starts on bar 0 of the cycle and is a whole number of cycles

Patterns
--------
A pattern is one bar of bass: a RHYTHM (onsets and durations on the 16-step
grid) crossed with a CONTOUR (which chord tone each successive note plays,
cycled). Every contour begins on the root, so the downbeat always carries the
bar's root and the scorer's reading is unaffected. The third in a contour
follows the bar's chord (minor third on a minor chord, major on a major one),
so every bass note is a chord tone and the Data row reads chord-tone 100 %.

    rhythms   half      2 notes   ||: 8 . . . . . . . 8 . . . . . . . :||
              quarter   4 notes   one per beat
              eighth    8 notes   one per half beat
              tresillo  6 notes   3+3+2, twice -- syncopated
    contours  pedal     R R R R ...
              fifth     R 5 R 5 ...
              arp       R 3 5 8 R 3 5 8 ...

12 patterns. The default split trains on 6, chosen so that every contour and
three of the four rhythms are seen, and holds out

    recombined  half-arp, quarter-pedal, eighth-fifth
                (rhythm and contour both seen, never together)
    new_rhythm  tresillo-pedal, tresillo-fifth, tresillo-arp
                (a rhythm never seen in training)

All 24 tonic chords are in BOTH splits, so the pattern is the only thing held
out. The pattern is fixed for a whole song, as in generate_synthetic_bass: a
training window comes from one song, so the model sees one realisation applied
to whatever chord the rule supplies.

Per-song variation, so the training set is not 24 x X copies of one song: bass
register (an octave lower where that stays at or above E1), pad inversion,
and velocities.

Outputs, per split (finetune = seen patterns, unseen = held-out patterns,
all = both), in the layout FramedDataset reads:

    <prefix>_<split>.pt / .length.pt / .pitch_shift_range.pt / .txt
    <prefix>_<split>.chords.pt     tonic chord per song, 0..23
    <prefix>_<split>.keys.pt       its root
    <prefix>_<split>.patterns.pt   pattern index per song, into PATTERNS
    <prefix>.manifest.json

    python -m midi_adapter.generate_v6_patterns --out_prefix $WORK/data/v6pat
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.chord_tracr_rule_model import (
    ChordTracrRuleModel, CHORD_NAMES, N_CHORDS, chord_root, chord_is_minor,
)

BAR = 16                      # subbeats per bar, as prepare_v4_data
CYCLE = 4                     # bars per cadence cycle
POLY = 16                     # polyphony slots, as la_cp16_v2
BASS_PROGRAM = 33             # electric bass (finger)
PAD_PROGRAM = 0               # acoustic grand piano
BASS_FAMILY = range(32, 40)   # GM bass programs, for reading generated bass

# Must match generate_synthetic_bass / the upstream preprocessing.
DURATION_TEMPLATES = np.array([
    1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128,
    192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096,
])
DURATION_BOUNDARIES = (DURATION_TEMPLATES[1:] + DURATION_TEMPLATES[:-1]) / 2.0

RHYTHMS: dict[str, list[tuple[int, int]]] = {
    'half':     [(0, 8), (8, 8)],
    'quarter':  [(0, 4), (4, 4), (8, 4), (12, 4)],
    'eighth':   [(2 * i, 2) for i in range(8)],
    'tresillo': [(0, 3), (3, 3), (6, 2), (8, 3), (11, 3), (14, 2)],
}
# Chord-tone degrees, cycled over the rhythm's notes. '3' is the bar's own
# third (3 or 4 semitones), '5' the fifth, '8' the octave.
CONTOURS: dict[str, list[str]] = {
    'pedal': ['R'],
    'fifth': ['R', '5'],
    'arp':   ['R', '3', '5', '8'],
}
PATTERNS: list[str] = [f'{r}-{c}' for r in RHYTHMS for c in CONTOURS]
DEFAULT_SEEN = ['half-pedal', 'half-fifth', 'quarter-fifth', 'quarter-arp',
                'eighth-pedal', 'eighth-arp']


def split_pattern(name: str) -> tuple[str, str]:
    r, c = name.split('-')
    return r, c


def pattern_class(name: str, seen: list[str]) -> str:
    """seen, or how an unseen pattern differs from everything trained:
    recombined (rhythm and contour each seen, never together), new_rhythm,
    new_contour, or new_both."""
    if name in seen:
        return 'seen'
    r, c = split_pattern(name)
    r_seen = any(split_pattern(s)[0] == r for s in seen)
    c_seen = any(split_pattern(s)[1] == c for s in seen)
    if r_seen and c_seen:
        return 'recombined'
    if c_seen:
        return 'new_rhythm'
    if r_seen:
        return 'new_contour'
    return 'new_both'


def _degree(deg: str, minor: bool) -> int:
    return {'R': 0, '3': 3 if minor else 4, '5': 7, '8': 12}[deg]


def bar_bass(pattern: str, root_pitch: int, minor: bool):
    """[(onset, dur, pitch)] for one bar of bass."""
    r, c = split_pattern(pattern)
    degs = CONTOURS[c]
    return [(on, dur, root_pitch + _degree(degs[i % len(degs)], minor))
            for i, (on, dur) in enumerate(RHYTHMS[r])]


def _dur_idx(d: int) -> int:
    return int(np.searchsorted(DURATION_BOUNDARIES, d))


def make_song(tonic: int, pattern: str, n_bars: int, cadence: torch.Tensor,
              rng: random.Random) -> torch.Tensor:
    """(n_bars * BAR, POLY * 4) uint8 raw CP, one song."""
    T = n_bars * BAR
    rows = np.full((T, POLY, 4), 255, dtype=np.uint8)
    count = np.zeros(T, dtype=np.int64)
    low_octave = rng.random() < 0.5            # per song: bass register
    inversion = rng.randrange(3)               # per song: pad voicing

    def put(t, prog, pitch, dur, vel):
        rows[t, count[t]] = (prog, pitch, _dur_idx(dur), vel)
        count[t] += 1

    for b in range(n_bars):
        chord = int(cadence[tonic][b % CYCLE])
        pc, minor = chord_root(chord), chord_is_minor(chord)
        t0 = b * BAR
        root = 36 + pc                                         # C2..B2
        if low_octave and root - 12 >= 28:                     # >= E1
            root -= 12
        bass = bar_bass(pattern, root, minor)
        # slot 0 first, on every step the bass sounds
        for on, dur, p in bass:
            put(t0 + on, BASS_PROGRAM, p, dur, 84 + rng.randint(-6, 6))
        third = 3 if minor else 4
        tones = [48 + pc, 48 + pc + third, 48 + pc + 7]
        for k in range(inversion):
            tones[k] += 12
        for p in sorted(tones):
            put(t0, PAD_PROGRAM, p, BAR, 64 + rng.randint(-6, 6))
    for t in range(T):
        if count[t] < POLY:
            rows[t, count[t], 0] = 254                         # EOS
    return torch.from_numpy(rows.reshape(T, POLY * 4))


# ---------------------------------------------------------------------------
# Reading a pattern back out of PROCESSED tokens (what v6_eval generates)
# ---------------------------------------------------------------------------

def bass_signatures(gen: torch.Tensor, spc: int = BAR):
    """Per bar, (rhythm, pattern) signatures of the bass, from processed tokens.

    gen : (B, T, subseq) processed tokens (program, pitch + 128*(dur+1)).
    Bass = any sounding note whose program is a GM bass (32-39), the lowest
    such note on a step. rhythm  = tuple of onset steps; pattern = tuple of
    (onset, interval above the bar's first bass note) with major and minor
    thirds merged, so a contour is the same pattern over either quality.
    Returns two nested lists [B][n_bars] of tuples.
    """
    B, T, W2 = gen.shape
    n_bars = T // spc
    pairs = gen[:, :n_bars * spc].reshape(B, n_bars, spc, W2 // 2, 2).cpu()
    prog = pairs[..., 0] % 128
    valid = (pairs[..., 0] < 127) & (pairs[..., 1] >= 128)
    is_bass = valid & (prog >= 32) & (prog < 40)
    pitch = torch.where(is_bass, pairs[..., 1] % 128, torch.full_like(prog, 999))
    low = pitch.min(-1).values                                  # (B, bars, spc)
    rhy, pat = [], []
    for i in range(B):
        rr, pp = [], []
        for b in range(n_bars):
            row = low[i, b].tolist()
            ons = [t for t, p in enumerate(row) if p != 999]
            rr.append(tuple(ons))
            if ons:
                ref = row[ons[0]]
                pp.append(tuple((t, 3 if row[t] - ref in (3, 4) else row[t] - ref)
                                for t in ons))
            else:
                pp.append(())
        rhy.append(rr)
        pat.append(pp)
    return rhy, pat


# ---------------------------------------------------------------------------

def write_split(prefix, split, songs):
    name = f'{prefix}_{split}'
    data = torch.cat([s['data'] for s in songs], 0)
    lengths = torch.tensor([len(s['data']) for s in songs])
    torch.save(data, f'{name}.pt')
    torch.save(lengths, f'{name}.length.pt')
    torch.save(torch.zeros(len(songs) * 2, dtype=torch.int8),
               f'{name}.pitch_shift_range.pt')
    torch.save(torch.tensor([s['tonic'] for s in songs], dtype=torch.int16),
               f'{name}.chords.pt')
    torch.save(torch.tensor([chord_root(s['tonic']) for s in songs],
                            dtype=torch.int8), f'{name}.keys.pt')
    torch.save(torch.tensor([PATTERNS.index(s['pattern']) for s in songs],
                            dtype=torch.int16), f'{name}.patterns.pt')
    with open(f'{name}.txt', 'w') as f:
        for i, s in enumerate(songs):
            f.write(f'{i}\tsynth\tchord={CHORD_NAMES[s["tonic"]]}\t'
                    f'pattern={s["pattern"]}\tbars={len(s["data"]) // BAR}\n')
    print(f'  {split:9s}: {len(songs):6d} songs, {int(lengths.sum()):8d} '
          f'subbeats, {tuple(data.shape)}')
    return len(songs)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    p.add_argument('--out_prefix', required=True)
    p.add_argument('--seen', nargs='+', default=DEFAULT_SEEN,
                   help=f'patterns in training. All: {" ".join(PATTERNS)}')
    p.add_argument('--unseen', nargs='*', default=None,
                   help='held-out patterns to write (default: every pattern '
                        'not in --seen)')
    p.add_argument('--songs_per_cell', type=int, default=20,
                   help='songs per (tonic chord, seen pattern). A multiple of '
                        '10 gives every cell the same number of val songs '
                        '(FramedDataset val = index %% 10 == 1)')
    p.add_argument('--unseen_songs_per_cell', type=int, default=4,
                   help='songs per (tonic chord, held-out pattern); these are '
                        'only prompts and the unseen probe, never trained on')
    p.add_argument('--n_bars', type=int, default=16,
                   help='bars per song, a whole number of 4-bar cycles; '
                        '>= 8 so a 128-subbeat window fits')
    p.add_argument('--minor_pattern', default='harmonic',
                   choices=['harmonic', 'natural'])
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    bad = [x for x in args.seen + (args.unseen or []) if x not in PATTERNS]
    if bad:
        sys.exit(f'unknown pattern(s) {bad}; choose from {PATTERNS}')
    if args.n_bars % CYCLE or args.n_bars < 8:
        sys.exit('--n_bars must be a multiple of 4 and at least 8')
    seen = [x for x in PATTERNS if x in args.seen]
    unseen = ([x for x in PATTERNS if x in args.unseen] if args.unseen is not None
              else [x for x in PATTERNS if x not in seen])
    if set(seen) & set(unseen):
        sys.exit(f'{set(seen) & set(unseen)} both seen and unseen')
    if args.songs_per_cell % 10:
        print(f'note: --songs_per_cell {args.songs_per_cell} is not a multiple '
              'of 10, so val songs are not spread evenly over the cells')

    rule = ChordTracrRuleModel(minor_pattern=args.minor_pattern)
    rng = random.Random(args.seed)

    print(f'rule: chord cadence, {args.minor_pattern} minor, all 24 tonic chords')
    print('patterns:')
    for x in PATTERNS:
        cls = pattern_class(x, seen) if (x in seen or x in unseen) else 'unused'
        print(f'  {x:16s} {cls}')

    def build(pats, n):
        out = []
        for c in range(N_CHORDS):
            for x in pats:
                for _ in range(n):
                    out.append({'tonic': c, 'pattern': x,
                                'data': make_song(c, x, args.n_bars,
                                                  rule.cadence, rng)})
        return out

    ft = build(seen, args.songs_per_cell)
    us = build(unseen, args.unseen_songs_per_cell)

    # Same three invariants prepare_v6_data checks on the corpus data.
    from midi_adapter.prepare_v6_data import check_invariants
    ok = check_invariants(ft + us, rule, BAR, POLY, exclude_bass=True, margin=0.25)
    if not ok:
        sys.exit('an invariant failed; not writing')

    # The pattern must read back as itself, through the same reader v6_eval
    # applies to generations (on processed tokens: pitch + 128*(dur+1)).
    def proc(raw):
        x = raw.long().view(1, raw.shape[0], POLY, 4)
        out = torch.zeros(1, raw.shape[0], POLY, 2, dtype=torch.long)
        out[..., 0] = x[..., 0]
        out[..., 1] = x[..., 1] + (x[..., 2] + 1) * 128
        out[x[..., 1] == 255] = 0          # pad: neither valid nor bass
        return out.view(1, raw.shape[0], POLY * 2)
    for x in seen + unseen:
        s = next(s for s in ft + us if s['pattern'] == x)
        _, pat = bass_signatures(proc(s['data']))
        if len(set(pat[0])) != 1:
            sys.exit(f'{x}: bars do not share one bass signature: {set(pat[0])}')

    print('\nwriting:')
    os.makedirs(os.path.dirname(args.out_prefix) or '.', exist_ok=True)
    counts = {'finetune': write_split(args.out_prefix, 'finetune', ft),
              'unseen': write_split(args.out_prefix, 'unseen', us),
              'all': write_split(args.out_prefix, 'all', ft + us)}
    manifest = {
        'rule': 'chord cadence', 'minor_pattern': args.minor_pattern,
        'synthetic': True, 'bar_subbeats': BAR, 'n_bars': args.n_bars,
        'patterns': PATTERNS, 'seen': seen, 'unseen': unseen,
        'classes': {x: pattern_class(x, seen) for x in seen + unseen},
        'songs_per_cell': args.songs_per_cell,
        'unseen_songs_per_cell': args.unseen_songs_per_cell,
        'splits': counts, 'seed': args.seed, 'invariants_ok': True,
    }
    with open(f'{args.out_prefix}.manifest.json', 'w') as f:
        json.dump(manifest, f, indent=1)
    print(f'\nmanifest -> {args.out_prefix}.manifest.json')


if __name__ == '__main__':
    main()
