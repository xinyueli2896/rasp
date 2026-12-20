"""Check RaspCompiledRuleSet against DeepMind's tracr compiler.

Writes the rule-set program in RASP (spc=1, input_shift=0, shift=1), compiles
it with tracr, runs both on random streams (following a progression, switching
per cycle, and noisy), and compares
  * the alive-rule bits, read from tracr's residual stream, with ours, and
  * tracr's decoded output -- the next-chord distribution, a categorical
    value -- with our 24-dim chord_next.
tracr's categorical s-ops are one-hot over VALUES, so its final s-op is
one-hot over distributions; ours writes the distribution over the 24 chords
directly (a fixed linear readout of tracr's one-hot).

Needs tracr (github.com/google-deepmind/tracr) with jax / haiku, with the
assemble.py key_size patch noted in models/tracr_check_progression_rule.py.
"""
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tracr.rasp import rasp
from tracr.compiler import compiling

from models.rasp_compiled_rule_set import RaspCompiledRuleSet, N_NUM

C, T = 24, 12
ours = RaspCompiledRuleSet(subbeats_per_chord=1, shift=1, input_shift=0)
R = ours.n_rules
PROG, REAL, W = ours.prog.tolist(), ours.real.tolist(), ours.rule_weights
INV = [{REAL[c][n]: n for n in range(N_NUM)} for c in range(C)]

first = rasp.Select(rasp.indices, rasp.indices, lambda k, q: k == 0)
tonic = rasp.categorical(rasp.Aggregate(first, rasp.tokens)).named('tonic')
phase = rasp.categorical(rasp.Map(lambda i: i % 4, rasp.indices)).named('phase')
phase_next = rasp.categorical(rasp.Map(lambda i: (i + 1) % 4, rasp.indices)).named('phase_next')
obs = rasp.categorical(rasp.SequenceMap(lambda c, x: INV[c].get(x, -1),
                                        tonic, rasp.tokens)).named('obs_num')
obs_ph = rasp.categorical(rasp.SequenceMap(lambda n, p: (n, p), obs, phase)).named('obs_ph')
same_cycle = rasp.Select(rasp.indices, rasp.indices,
                         lambda k, q: k // 4 == (q + 1) // 4 and k <= q)
alive = []
for r in range(R):
    mis = rasp.numerical(rasp.Map(lambda np_, r=r: 1 if np_[0] != PROG[r][np_[1]] else 0,
                                  obs_ph)).named(f'mismatch_{r}')
    dead = rasp.numerical(rasp.Aggregate(same_cycle, mis, default=0)).named(f'dead_{r}')
    alive.append(rasp.categorical(rasp.Map(lambda x: 1 if x == 0 else 0, dead))
                 .named(f'alive_{r}'))
aset = rasp.categorical(rasp.SequenceMap(lambda a, b: (a, b), alive[0], alive[1])) \
    .named('aset_1')
for r in range(2, R):
    aset = rasp.categorical(rasp.SequenceMap(lambda s, a: s + (a,), aset, alive[r])) \
        .named(f'aset_{r}')


def numeral_mix(s, p):
    S = [r for r in range(R) if s[r]] or list(range(R))
    z = sum(W[r] for r in S)
    mix = {}
    for r in S:
        mix[PROG[r][p]] = mix.get(PROG[r][p], 0) + W[r] / z
    return tuple(sorted((n, round(w, 6)) for n, w in mix.items()))


numeral = rasp.categorical(rasp.SequenceMap(numeral_mix, aset, phase_next)).named('numeral')
chord_next = rasp.categorical(rasp.SequenceMap(
    lambda c, mix: tuple(sorted((REAL[c][n], w) for n, w in mix)), tonic, numeral)
).named('chord_next')

model = compiling.compile_rasp_to_model(chord_next, vocab=set(range(C)),
                                        max_seq_len=T, compiler_bos='BOS')
n_layers = len([k for k in model.params if k.endswith('linear_1')])
print(f'tracr: {n_layers} layers, residual {model.params["token_embed"]["embeddings"].shape[1]}')

labels = [str(l) for l in model.residual_labels]
alive_dims = [next(i for i, l in enumerate(labels)
                   if l.startswith(f'alive_{r}') and l.endswith(':1')) for r in range(R)]

random.seed(0)
worst_out = worst_alive = 0.0
n = 0
for trial in range(200):
    tonic_c = random.randrange(C)
    kind = trial % 3
    seq = []
    for cyc in range(T // 4):
        r = random.randrange(R)
        seq += [REAL[tonic_c][PROG[r][b]] for b in range(4)]
        if kind == 0 and cyc == 0:
            seq = seq * (T // 4)
            break
    seq = seq[:T]
    if kind == 2:
        seq = [random.randrange(C) if (i and random.random() < 0.2) else s
               for i, s in enumerate(seq)]
    out = model.apply(['BOS'] + seq)
    want = np.zeros((T, C))
    for t, dist in enumerate(out.decoded[1:]):
        for c, w in dist:
            want[t, c] += w
    got, h = ours(torch.tensor([seq]), return_hidden=True)
    worst_out = max(worst_out, float(np.abs(got[0].numpy() - want).max()))
    res = np.asarray(out.residuals[-1])[0, 1:]
    a_tr = res[:, alive_dims]
    a_us = h[0, :, ours.B['ALIVE']:ours.B['ALIVE'] + R].numpy()
    worst_alive = max(worst_alive, float(np.abs(a_tr - a_us).max()))
    n += T
print(f'positions compared {n}: max |alive diff| {worst_alive:.1e}, '
      f'max |chord_next diff| {worst_out:.1e}')
