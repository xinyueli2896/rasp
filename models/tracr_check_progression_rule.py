"""Check RaspCompiledProgressionRule against DeepMind's tracr compiler.

Writes the two-progression program in RASP, compiles it with tracr, and
compares tracr's decoded output with ours at every position (spc=1,
input_shift=0, key_select='first'). Also prints tracr's layer layout.

Needs tracr (github.com/google-deepmind/tracr) with jax/haiku. tracr's
assembler sizes heads by their QK matrices only, so two heads in one layer
with value spaces of different sizes (tonic: 24, rule: 2) fail to assemble;
patch tracr/compiler/assemble.py line ~133 to

    key_size = max(max(max(h.w_qk.matrix.shape), max(h.w_ov.matrix.shape)) for h in heads)

Result 2026-12-19: 3600/3600 positions agree; tracr layer 1 = 2 heads +
8-neuron MLP, layer 2 MLP = 96 neurons, as in ours.
"""
import sys, itertools, random
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))))
import torch
from tracr.rasp import rasp
from tracr.compiler import compiling
from models.rasp_compiled_progression_rule import RaspCompiledProgressionRule, build_prog, build_real

PROG, REAL = build_prog().tolist(), build_real().tolist()
R, C, N = 2, 24, 4
T = 12

tokens = rasp.tokens                       # each token = (observed chord, rule id)
chord = rasp.categorical(rasp.Map(lambda t: t[0], tokens)).named('chord')
rule_tok = rasp.categorical(rasp.Map(lambda t: t[1], tokens)).named('rule_tok')
first = rasp.Select(rasp.indices, rasp.indices, lambda k, q: k == 0).named('is_first')
tonic = rasp.categorical(rasp.Aggregate(first, chord)).named('tonic')
rule = rasp.categorical(rasp.Aggregate(first, rule_tok)).named('rule')
phase_next = rasp.categorical(rasp.Map(lambda i: (i + 1) % 4, rasp.indices)).named('phase_next')
numeral = rasp.categorical(rasp.SequenceMap(lambda r, p: PROG[r][p], rule, phase_next)).named('numeral')
chord_next = rasp.categorical(rasp.SequenceMap(lambda c, n: REAL[c][n], tonic, numeral)).named('chord_next')

vocab = set(itertools.product(range(C), range(R)))
model = compiling.compile_rasp_to_model(chord_next, vocab=vocab, max_seq_len=T, compiler_bos='BOS')

# structure
print('residual dims:', model.params['token_embed']['embeddings'].shape[1])
for k, v in model.params.items():
    if 'mlp' in k and 'linear_1' in k: print(k, 'hidden', v['w'].shape[1])
    if 'attn' in k and 'query' in k: print(k, 'q', v['w'].shape)
print('layers:', [k for k in model.params if k.endswith('linear_1') or k.endswith('query')])

ours = RaspCompiledProgressionRule(subbeats_per_chord=1, shift=1, input_shift=0, key_select='first')
random.seed(0)
bad = n = 0
for trial in range(300):
    r = random.randrange(R)
    obs = [random.randrange(C) for _ in range(T)]
    out = model.apply(['BOS'] + [(c, r) for c in obs]).decoded[1:]
    mine = ours(torch.tensor([obs]), torch.tensor([r]))[0].argmax(-1).tolist()
    n += T; bad += sum(a != b for a, b in zip(out, mine))
print(f'positions compared {n}, disagreements {bad}')
import numpy as np
for k, v in model.params.items():
    w = np.asarray(v['w']) if 'w' in v else None
    if k.endswith('linear_1'): print(k, 'active hidden', int((np.abs(w).sum(0) > 0).sum()))
    if k.endswith('value'):
        nh = model.model_config.num_heads; ks = model.model_config.key_size
        print(k, 'active heads', sum(int(np.abs(w[:, h*ks:(h+1)*ks]).sum() > 0) for h in range(nh)))
