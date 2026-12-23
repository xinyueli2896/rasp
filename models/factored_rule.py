"""
A compiled rule with a rule id: the factored generalisation of v6's cadence.

v6 (models/rasp_compiled_chord_rule.py) compiles ONE rule,

    tonic      = Aggregate(Select(is_first, is_first, ==), tokens)
    chord_next = SequenceMap(CADENCE[tonic][p], tonic, phase_next)

so changing the progression means rebuilding the model. This module compiles
a LIBRARY of rules, chosen by a rule id the prompt carries, by factoring the
lookup in two:

    tonic   = Aggregate(Select(is_first, is_first, ==), tokens)       head 1
    rule    = Aggregate(Select(is_first, is_first, ==), rule_tokens)  head 2
    step    = SequenceMap(PROG[rule][p],  rule,  phase_next)          MLP 1
    out_k   = SequenceMap(REAL_k[tonic][s], tonic, step)              MLP 2

`step` is the rule's abstract symbol for the next bar -- a Roman numeral for
a chord progression, a (jins, degree, focal note) triple for a maqam seyir --
and each output block `out_k` realises it on the tonic. PROG knows nothing
about keys and REAL knows nothing about rules, which is the factoring the
held-out-rule and inference-time-swap experiments rely on.

Why two MLPs rather than one: a Tracr categorical SequenceMap takes two
inputs and compiles to one hidden neuron per input pair (Lindner et al. 2023,
App. D.1). A three-input function (rule, tonic, phase) must be chained.

Phase runs over a fixed `period`. Every rule's own cycle length must divide
it (the chord library uses 24, which 4, 8 and 12 all divide), so one phase
subspace serves rules of different lengths with no bar counter.

Everything is a non-persistent buffer, as in v6: no trainable parameters,
and checkpoints carry none of it. Both heads share one Select (the first
slot), so they are computed with one attention pattern and two OV maps --
exactly what two Tracr heads with identical W_QK compute.

Alignment arguments (subbeats_per_chord, shift, input_shift) and the BOS
handling are v6's verbatim.

Residual stream, one orthogonal subspace per s-op:

    tokens    V_tok    observed token at t
    rule_in   R        rule id, written at the first slot only
    tonic     V_tok    head 1
    rule      R        head 2
    phase_next P       positional
    step      S        MLP 1
    out_k     W_k      MLP 2, one block per realisation table
    is_first  1        marks the slot holding beat 0
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Realisation:
    """One output block: for each (tonic, step) the dims that turn on.

    table[tonic][step] is a list of indices in 0..width-1. A one-hot output
    (a chord, a pitch class) lists one index; a set-valued view (the pitch
    classes of a jins) lists several.
    """
    name: str
    width: int
    table: list[list[list[int]]]


class FactoredCompiledRule(nn.Module):
    """Two attention heads and two MLPs: out = REAL[tonic][PROG[rule][phase]]."""

    def __init__(
        self,
        n_tokens: int,
        prog: torch.Tensor,                 # (R, period) -> step index
        n_steps: int,
        realisations: list[Realisation],
        implied_tokens: torch.Tensor,       # (R, n_tokens, period) -> token
        subbeats_per_chord: int = 1,
        shift: int = 1,
        input_shift: int = 0,
        attn_scale: float = 100.0,
        bos_beta: float = 0.5,
        view: str | None = None,
        default_rule: int = 0,
    ):
        super().__init__()
        prog = torch.as_tensor(prog, dtype=torch.long)
        R, P = prog.shape
        if int(prog.min()) < 0 or int(prog.max()) >= n_steps:
            raise ValueError('prog holds a step index outside 0..n_steps-1')
        self.n_tokens, self.n_rules, self.period, self.n_steps = n_tokens, R, P, n_steps
        self.subbeats_per_chord = int(subbeats_per_chord)
        self.shift = int(shift)
        self.input_shift = int(input_shift)
        self.attn_scale = attn_scale
        self.bos_beta = bos_beta
        self.default_rule = int(default_rule)
        self.first_index = -self.input_shift

        # --- residual layout ------------------------------------------------
        spans: dict[str, tuple[int, int]] = {}
        off = 0
        for name, w in [('tokens', n_tokens), ('rule_in', R), ('tonic', n_tokens),
                        ('rule', R), ('phase_next', P), ('step', n_steps)]:
            spans[name] = (off, w); off += w
        for r in realisations:
            if r.name in spans:
                raise ValueError(f'duplicate subspace name {r.name!r}')
            spans[r.name] = (off, r.width); off += r.width
        spans['is_first'] = (off, 1); off += 1
        self.spans = spans
        self.d_model = off
        self.out_names = [r.name for r in realisations]

        # Views handed to the adapter. One per output block, plus:
        #   step      the abstract symbol only: the adapter realises it itself
        #   computed  everything the network computed
        #   full      the whole stream minus is_first
        views = {r.name: [spans[r.name]] for r in realisations}
        views['step'] = [spans['step']]
        views['computed'] = [spans[k] for k in ('tonic', 'rule', 'phase_next', 'step')] + \
                            [spans[r.name] for r in realisations]
        views['full'] = [spans[k] for k in spans if k != 'is_first']
        self.views = views
        self.view = view or realisations[0].name
        if self.view not in views:
            raise ValueError(f'view must be one of {sorted(views)}, got {self.view!r}')
        self.rule_d_model = sum(w for _, w in views[self.view])

        d = self.d_model
        tb, _ = spans['tokens']; rib, _ = spans['rule_in']
        kb, _ = spans['tonic']; rb, _ = spans['rule']
        pb, _ = spans['phase_next']; sb, _ = spans['step']
        fb, _ = spans['is_first']

        self.register_buffer('prog', prog, persistent=False)
        self.register_buffer('implied_tokens', torch.as_tensor(implied_tokens, dtype=torch.long),
                             persistent=False)

        W_E = torch.zeros(n_tokens, d); W_E[:, tb:tb + n_tokens] = torch.eye(n_tokens)
        W_R = torch.zeros(R, d);        W_R[:, rib:rib + R] = torch.eye(R)
        W_phase_next = torch.zeros(P, d); W_phase_next[:, pb:pb + P] = torch.eye(P)
        self.register_buffer('W_E', W_E, persistent=False)
        self.register_buffer('W_R', W_R, persistent=False)
        self.register_buffer('W_phase_next', W_phase_next, persistent=False)

        # --- attention: both heads Select the first slot --------------------
        W_Q = torch.zeros(d, d); W_K = torch.zeros(d, d)
        for p in range(P):                   # every query position asks ...
            W_Q[fb, pb + p] = 1.0
        W_K[fb, fb] = 1.0                    # ... for the slot marked is_first
        W_V = torch.zeros(d, d); W_O = torch.zeros(d, d)
        for i in range(n_tokens):            # head 1: tokens -> tonic
            W_V[kb + i, tb + i] = 1.0; W_O[kb + i, kb + i] = 1.0
        for i in range(R):                   # head 2: rule_in -> rule
            W_V[rb + i, rib + i] = 1.0; W_O[rb + i, rb + i] = 1.0
        for name, t in [('W_Q', W_Q), ('W_K', W_K), ('W_V', W_V), ('W_O', W_O)]:
            self.register_buffer(name, t, persistent=False)

        # --- MLP 1: SequenceMap((rule, phase_next) -> step) -----------------
        n1 = R * P
        W1_in = torch.zeros(n1, d); b1 = torch.full((n1,), -1.0); W1_out = torch.zeros(d, n1)
        for r in range(R):
            for p in range(P):
                n = r * P + p
                W1_in[n, rb + r] = 1.0; W1_in[n, pb + p] = 1.0
                W1_out[sb + int(prog[r, p]), n] = 1.0
        self.register_buffer('W1_in', W1_in, persistent=False)
        self.register_buffer('b1', b1, persistent=False)
        self.register_buffer('W1_out', W1_out, persistent=False)

        # --- MLP 2: SequenceMap((tonic, step) -> out_k), all blocks ---------
        n2 = n_tokens * n_steps
        W2_in = torch.zeros(n2, d); b2 = torch.full((n2,), -1.0); W2_out = torch.zeros(d, n2)
        for k in range(n_tokens):
            for s in range(n_steps):
                n = k * n_steps + s
                W2_in[n, kb + k] = 1.0; W2_in[n, sb + s] = 1.0
                for r in realisations:
                    ob, _ = spans[r.name]
                    for j in r.table[k][s]:
                        W2_out[ob + j, n] = 1.0
        self.register_buffer('W2_in', W2_in, persistent=False)
        self.register_buffer('b2', b2, persistent=False)
        self.register_buffer('W2_out', W2_out, persistent=False)

    # ------------------------------------------------------------------

    def view_dims(self, view: str | None = None) -> list[int]:
        view = view or self.view
        if view not in self.views:
            raise ValueError(f'view must be one of {sorted(self.views)}, got {view!r}')
        return [b + i for b, n in self.views[view] for i in range(n)]

    def phase_at(self, T: int, device, shift: int = 0) -> torch.Tensor:
        t = torch.arange(T, device=device) + shift
        return (t // self.subbeats_per_chord) % self.period

    def _rule_ids(self, rule_id, B: int, device) -> torch.Tensor:
        if rule_id is None:
            rule_id = self.default_rule
        r = torch.as_tensor(rule_id, device=device, dtype=torch.long)
        return r.expand(B) if r.dim() == 0 else r

    def embed(self, idx: torch.Tensor, rule_id=None) -> torch.Tensor:
        B, T = idx.shape
        dev = idx.device
        x = (self.W_E[idx]
             + self.W_phase_next[self.phase_at(T, dev, self.input_shift + self.shift)].unsqueeze(0))
        if 0 <= self.first_index < T:
            fb, _ = self.spans['is_first']
            x = x.clone()
            x[:, self.first_index, fb] = 1.0
            x[:, self.first_index] += self.W_R[self._rule_ids(rule_id, B, dev)]
        return x

    def attention(self, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[1]
        Q, K, V_ = x @ self.W_Q.t(), x @ self.W_K.t(), x @ self.W_V.t()
        scores = (Q @ K.transpose(-1, -2)) * self.attn_scale
        causal = torch.ones(T, T, device=x.device, dtype=torch.bool).tril()
        scores = scores.masked_fill(~causal, -1e30)
        bos = scores.new_full(scores.shape[:-1] + (1,), self.bos_beta * self.attn_scale)
        attn = F.softmax(torch.cat([bos, scores], dim=-1), dim=-1)[..., 1:]
        return x + (attn @ V_) @ self.W_O.t()

    def mlp1(self, x):
        return x + F.relu(x @ self.W1_in.t() + self.b1) @ self.W1_out.t()

    def mlp2(self, x):
        return x + F.relu(x @ self.W2_in.t() + self.b2) @ self.W2_out.t()

    def forward(self, idx: torch.Tensor, rule_id=None, return_hidden: bool = False):
        """idx: (B, T) observed tokens -> first output block (B, T, W_0)."""
        h = self.mlp2(self.mlp1(self.attention(self.embed(idx.long(), rule_id))))
        b, w = self.spans[self.out_names[0]]
        out = h[:, :, b:b + w]
        return (out, h) if return_hidden else out

    def rule_hidden(self, idx: torch.Tensor, view: str | None = None, rule_id=None):
        _, h = self(idx, rule_id=rule_id, return_hidden=True)
        return h[..., self.view_dims(view)]

    def implied_stream(self, tonic: torch.Tensor, T: int, device, rule_id=None) -> torch.Tensor:
        """(B, T) the token stream rule `rule_id` implies for each tonic."""
        tonic = tonic.to(device).long()
        r = self._rule_ids(rule_id, tonic.shape[0], device)
        ph = self.phase_at(T, device, self.input_shift)
        return self.implied_tokens.to(device)[r, tonic][:, ph]

    def build_rule_hidden_analytic(self, tonic: torch.Tensor, T: int, device=None,
                                   view: str | None = None, rule_id=None) -> torch.Tensor:
        """v6's method: reconstruct the implied stream, then run the program."""
        device = device or tonic.device
        stream = self.implied_stream(tonic, T, device, rule_id)
        h = self.mlp2(self.mlp1(self.attention(self.embed(stream, rule_id))))
        if self.input_shift < 0:
            h = h.clone(); h[:, 0] = 0.0
        return h[..., self.view_dims(view)]

    def expected(self, tonic: torch.Tensor, T: int, rule_id=None, block: str | None = None):
        """(B, T) index of the active dim of a one-hot output block at each
        position, from the tables alone (for data prep and metrics)."""
        block = block or self.out_names[0]
        h = self.build_rule_hidden_analytic(tonic, T, view=block, rule_id=rule_id)
        return h.argmax(-1)

    def parameters(self, recurse=True):
        return iter([])

    def named_parameters(self, prefix='', recurse=True, remove_duplicate=True):
        return iter([])
