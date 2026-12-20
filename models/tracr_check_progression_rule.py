"""Check RaspCompiledProgressionRule against DeepMind's tracr compiler.

Our model has no rule input and puts 0.5 / 0.5 on IV and ii at bar 1. tracr's
categorical s-ops are one-hot, so a 50/50 output is not one tracr program;
it is the average of two. This writes v6's program once per progression,

    tonic      = Aggregate(Select(indices, indices, k == 0), tokens)
    chord_next = SequenceMap(lambda c, p: CADENCE_r[c][p], tonic, phase_next)

compiles each with tracr, and checks that ours equals the mean of their
one-hot outputs at every position (spc=1, input_shift=0, key_select='first').
It also prints tracr's layer layout and MLP sizes.

Needs tracr (github.com/google-deepmind/tracr) with jax / haiku. Stock tracr
sizes each head by its QK matrix only, so a head whose value space (24
chords) is wider than its QK space fails to assemble -- this hits v6's own
program too. Patch tracr/compiler/assemble.py line ~133 to

    key_size = max(max(max(h.w_qk.matrix.shape), max(h.w_ov.matrix.shape)) for h in heads)

Result 2026-12-20: 3600 positions, max |ours - mean(tracr)| = 0.
"""
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tracr.rasp import rasp
from tracr.compiler import compiling

from models.rasp_compiled_progression_rule import (
    RaspCompiledProgressionRule, build_cadences,
)

C, T = 24, 12
CAD = build_cadences().tolist()                     # (R, 24, 4)


def program(cad):
    first = rasp.Select(rasp.indices, rasp.indices, lambda k, q: k == 0)
    tonic = rasp.categorical(rasp.Aggregate(first, rasp.tokens)).named('tonic')
    phase_next = rasp.categorical(rasp.Map(lambda i: (i + 1) % 4, rasp.indices))
    return rasp.categorical(rasp.SequenceMap(lambda c, p: cad[c][p], tonic,
                                             phase_next)).named('chord_next')


models = [compiling.compile_rasp_to_model(program(cad), vocab=set(range(C)),
                                          max_seq_len=T, compiler_bos='BOS')
          for cad in CAD]
for r, m in enumerate(models):
    print(f'tracr program {r}: residual {m.params["token_embed"]["embeddings"].shape[1]}')
    for k, v in m.params.items():
        if k.endswith('linear_1'):
            print(f'  {k}: active hidden {int((np.abs(np.asarray(v["w"])).sum(0) > 0).sum())}')

ours = RaspCompiledProgressionRule(subbeats_per_chord=1, shift=1, input_shift=0,
                                   key_select='first')
random.seed(0)
worst = n = 0
for _ in range(300):
    obs = [random.randrange(C) for _ in range(T)]
    want = np.zeros((T, C))
    for m in models:
        for t, c in enumerate(m.apply(['BOS'] + obs).decoded[1:]):
            want[t, c] += 1.0 / len(models)
    got = ours(torch.tensor([obs]))[0].numpy()
    worst = max(worst, float(np.abs(got - want).max()))
    n += T
print(f'positions compared {n}, max |ours - mean(tracr)| {worst:.1e}')
