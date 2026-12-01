"""
Synthetic maqam melodies that follow the seyir rule of models/maqam_rule.py.

The maqam counterpart of generate_synthetic_bass.py: one melodic line, one
phrase phase per bar, four bars to a seyir cycle.

    bar % 4 == 0   establish  notes from the lower jins on the tonic,
                              the bar opens on the tonic
    bar % 4 == 1   ascend     lower jins, the bar ends on the ghammaz
    bar % 4 == 2   pivot      upper jins on the ghammaz, ends on the ghammaz
    bar % 4 == 3   qafla      lower jins, descends and ends on the tonic

Within a bar the melody is a mostly stepwise walk over the pitches of the jins
in force, so every note is a jins tone and the bar's last note is the phase's
focal pitch. Each bar has 4 beats (one CP subbeat per beat) with an optional
split of a beat into two eighths (off by default:
on the 1-subbeat-per-beat CP grid both eighths would share one subbeat).

Only the 12-tone maqamat are generated (decision 2026-12-01).

Outputs (same layout as generate_synthetic_bass.py, plus labels):
  <out_pt>.pt                    CP tensor data, songs concatenated
  <out_pt>.length.pt             per-song length in subbeats
  <out_pt>.pitch_shift_range.pt  zeros: transposition is done by --tonics
  <out_pt>.labels.pt             dict: maqam id, tonic, per-bar jins / focus tokens
  <out_pt>.txt                   song index -> maqam, tonic, MIDI file name

Held-out tonic example (train on 9 tonics, hold out F#, G#, B):
  python -m midi_adapter.generate_synthetic_maqam --n_songs 3000 \\
      --tonics 0 1 2 3 4 5 7 9 10 --out_pt data/maqam_train
  python -m midi_adapter.generate_synthetic_maqam --n_songs 600 \\
      --tonics 6 8 11 --out_pt data/maqam_heldout --seed 7
"""
from __future__ import annotations

import argparse
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.maqam_rule import (
    AJNAS, MAQAM_NAMES, N_PC, PC_NAMES, jins_token, seyir,
)

BEATS_PER_BAR = 4
CONSTANT_TEMPO = 90.0
SECONDS_PER_BEAT = 60.0 / CONSTANT_TEMPO
PROGRAM = 73              # GM flute, the closest GM voice to a ney
LOW, HIGH = 55, 84        # G3 .. C6


def _jins_pitches(jins: str, root_pc: int, tonic_pitch: int) -> list[int]:
    """MIDI pitches of a jins on root_pc, placed at or above the tonic pitch,
    so the upper jins sits above the lower one as in a real seyir."""
    base = tonic_pitch + (root_pc - tonic_pitch) % N_PC
    return [base + i for i in AJNAS[jins]]


def _walk(pitches: list[int], start: int, end: int, n: int, rng: random.Random) -> list[int]:
    """n pitches from `pitches`: start near `start`, end exactly on `end`,
    moving mostly by step through the sorted collection."""
    pitches = sorted(pitches)
    idx = min(range(len(pitches)), key=lambda i: abs(pitches[i] - start))
    end_idx = pitches.index(end)
    out = []
    for k in range(n - 1):
        remaining = n - 1 - k
        gap = end_idx - idx
        if abs(gap) >= remaining:            # must head for the goal now
            idx += 1 if gap > 0 else -1
        else:
            idx += rng.choice([-1, 0, 1, 1] if gap > 0 else [-1, -1, 0, 1])
        idx = max(0, min(len(pitches) - 1, idx))
        out.append(pitches[idx])
    out.append(end)
    return out


def generate_song(maqam: str, tonic: int, n_bars: int, rng: random.Random,
                  eighth_prob: float = 0.0):
    """Returns (notes, jins_tokens, focus_tokens). notes: (start_beat, dur_beats, pitch)."""
    tonic_pitch = 60 + tonic if 60 + tonic + 12 <= HIGH else 48 + tonic
    tonic_pitch = max(LOW, tonic_pitch)
    notes, jins_tok, focus_tok = [], [], []
    prev = tonic_pitch
    for bar in range(n_bars):
        jins, root, focus = seyir(maqam)[bar % 4]
        pitches = _jins_pitches(jins, (tonic + root) % N_PC, tonic_pitch)
        if root == 0:                            # lower jins: also allow the ghammaz
            gh = tonic_pitch + seyir(maqam)[2][1]
            pitches = sorted(set(pitches) | {gh})
        goal = tonic_pitch + focus
        # rhythm: 4 beats, some split into two eighths
        durs = []
        for _ in range(BEATS_PER_BAR):
            durs += [0.5, 0.5] if rng.random() < eighth_prob else [1.0]
        start_pitch = tonic_pitch if bar % 4 == 0 else prev
        line = _walk(pitches, start_pitch, goal, len(durs), rng)
        if bar % 4 == 0:
            line[0] = tonic_pitch
        t = bar * BEATS_PER_BAR
        for d, p in zip(durs, line):
            notes.append((t, d, p)); t += d
        prev = line[-1]
        jins_tok.append(jins_token(jins, tonic + root))
        focus_tok.append((tonic + focus) % N_PC)
    return notes, jins_tok, focus_tok


def _to_pretty_midi(notes):
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(initial_tempo=CONSTANT_TEMPO)
    inst = pretty_midi.Instrument(program=PROGRAM)
    for s, d, p in notes:
        inst.notes.append(pretty_midi.Note(velocity=80, pitch=int(p),
                                           start=s * SECONDS_PER_BEAT,
                                           end=(s + d) * SECONDS_PER_BEAT))
    pm.instruments.append(inst)
    return pm


def _to_cp(notes, n_subbeats: int, max_polyphony: int = 4) -> torch.Tensor:
    """CP rows as generate_synthetic_bass._preprocess_pm writes them: one
    subbeat per beat, [program, pitch, duration bucket, velocity] per slot,
    254 marks the end of a subbeat. Eighth notes share their beat's subbeat."""
    from midi_adapter.generate_synthetic_bass import DURATION_BOUNDARIES
    rolls = np.full((n_subbeats, max_polyphony, 4), 255, dtype=np.uint8)
    counts = np.zeros(n_subbeats, dtype=np.uint8)
    for s, d, p in notes:
        i = int(s)
        if 0 <= i < n_subbeats and counts[i] < max_polyphony:
            dur = int(np.searchsorted(DURATION_BOUNDARIES, max(1, round(d))))
            rolls[i, counts[i]] = [PROGRAM, p, dur, 80]
            counts[i] += 1
    for i in range(n_subbeats):
        if counts[i] < max_polyphony:
            rolls[i, counts[i], 0] = 254
    return torch.tensor(rolls.reshape(n_subbeats, max_polyphony * 4), dtype=torch.uint8)


def generate_dataset(n_songs: int, out_pt: str, n_bars: int = 16,
                     maqamat: list[str] | None = None, tonics: list[int] | None = None,
                     seed: int = 42, out_dir: str | None = None,
                     eighth_prob: float = 0.0) -> None:
    rng = random.Random(seed)
    maqamat = maqamat or MAQAM_NAMES
    tonics = tonics if tonics is not None else list(range(N_PC))
    n_sub = n_bars * BEATS_PER_BAR
    data, lines = [], []
    labels = {'maqam_names': maqamat, 'maqam': [], 'tonic': [], 'jins': [], 'focus': []}
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    for i in range(n_songs):
        mid = rng.randrange(len(maqamat))
        tonic = rng.choice(tonics)
        notes, jt, ft = generate_song(maqamat[mid], tonic, n_bars, rng, eighth_prob)
        data.append(_to_cp(notes, n_sub))
        labels['maqam'].append(mid); labels['tonic'].append(tonic)
        labels['jins'].append(jt); labels['focus'].append(ft)
        name = f'maqam_{i:06d}.mid'
        if out_dir:
            _to_pretty_midi(notes).write(os.path.join(out_dir, name))
        lines.append(f'{i}\t{maqamat[mid]}\t{PC_NAMES[tonic]}\t{name}')
    out_parent = os.path.dirname(out_pt)
    if out_parent:
        os.makedirs(out_parent, exist_ok=True)
    torch.save(torch.cat(data, 0), f'{out_pt}.pt')
    torch.save(torch.tensor([n_sub] * n_songs), f'{out_pt}.length.pt')
    torch.save(torch.zeros(n_songs, 2, dtype=torch.int8), f'{out_pt}.pitch_shift_range.pt')
    labels = {k: (torch.tensor(v) if k != 'maqam_names' else v) for k, v in labels.items()}
    torch.save(labels, f'{out_pt}.labels.pt')
    with open(f'{out_pt}.txt', 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'Saved {n_songs} songs ({n_bars} bars) to {out_pt}.*')


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    p.add_argument('--n_songs', type=int, default=3000)
    p.add_argument('--n_bars', type=int, default=16)
    p.add_argument('--maqamat', nargs='*', default=None, choices=MAQAM_NAMES)
    p.add_argument('--tonics', nargs='*', type=int, default=None)
    p.add_argument('--eighth_prob', type=float, default=0.0,
                   help="chance a beat splits into two eighths; keep 0 for the 1-subbeat-per-beat CP grid, where both eighths land on one subbeat")
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--out_pt', required=True)
    p.add_argument('--out_dir', default=None, help='also write .mid files here')
    a = p.parse_args()
    generate_dataset(a.n_songs, a.out_pt, a.n_bars, a.maqamat, a.tonics, a.seed,
                     a.out_dir, a.eighth_prob)


if __name__ == '__main__':
    main()
