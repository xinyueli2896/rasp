"""
A compiled rule model that holds TWO progressions, built like v6's, with no
rule input: at bar 1 it predicts IV and ii at 50 / 50.

v6 (models/rasp_compiled_chord_rule.py) compiles one cadence:

    tonic      = Aggregate(Select(is_first, is_first, ==), tokens)
    chord_next = SequenceMap(lambda c, p: CADENCE[c][p], tonic, phase_next)

This module compiles the same program with the progression made a variable.
The rule is factored into a progression over Roman numerals and its
realization in the tonic's key:

    tonic      = Aggregate(Select(is_first, is_first, ==), tokens)      head
    rule       = the prior over progressions, a constant: 1/R each      embedding
    numeral    = SequenceMap(lambda r, p: PROG[r][p], rule, phase_next) MLP 1
    chord_next = SequenceMap(lambda c, n: REAL[c][n], tonic, numeral)   MLP 2

    PROG[0] = I  IV V I        PROG[1] = I  ii V I

    REAL[c][I]  = c                      the tonic chord itself
    REAL[c][IV] = root+5, c's quality    IV in major, iv in minor
    REAL[c][ii] = root+2, minor          ii in major; in minor the ii° is
                                         labelled by its minor third, the
                                         way every v6 bar's quality is read
    REAL[c][V]  = root+7, major          harmonic minor (natural: c's quality)

The two progressions agree on bars 0, 2 and 3 and differ only on bar 1, IV
against ii. With rule_weights=(1, 0) the program computes exactly v6's
CADENCE, so its chord_next equals RaspCompiledChordRule's on every input
(tested).

Where the rule comes from
-------------------------
Nowhere: the model takes only the chord stream, exactly v6's input. The rule
block holds a fixed prior over the progressions (uniform by default, i.e.
0.5 / 0.5), written into every position like the positional subspaces. MLP 1's
pair neurons are ReLU(rule_r + phase_p - 1), so each fires at the rule's
weight and the numeral block holds the mixture: 1.0 on I or V where the two
progressions agree, 0.5 IV + 0.5 ii at bar 1. MLP 2's neurons are
ReLU(tonic_c + numeral_n - 1), so the mixture passes through: at bar 1 the
output is 0.5 on the IV chord and 0.5 on the ii chord, and 1.0 on the agreed
chord elsewhere. Which of the two a song plays is left to the base model.

The output equals the average of two single-progression Tracr programs (each
v6's program with its own cadence table); models/tracr_check_progression_rule.py
compiles both with tracr and checks that. A rule weight other than uniform
(rule_weights) gives the corresponding weighted mixture.

What the adapter reads is unchanged: the default view is chord_next, 24 wide,
at the same residual dims as v6, so CPYinyangCrossAttention is built the same
way and the adapter interface (cross attention into rule_hidden) is the same.

Residual stream (R = number of rules, 2 by default), d = 81 + R + 4 = 87:

    dims  0-23 : tokens      one-hot observed chord at t        (v6)
    dims 24-47 : tonic       written by the head                (v6)
    dims 48-51 : phase       positional                         (v6)
    dims 52-55 : phase_next  positional                         (v6)
    dims 56-79 : chord_next  written by MLP 2 -- the output     (v6)
    dim  80    : is_first                                       (v6)
    dims 81-82 : rule        the constant prior over progressions
    dims 83-86 : numeral     written by MLP 1: I, ii, IV, V

MLP 1 has R x 4 = 8 pair neurons, MLP 2 has 24 x 4 = 96, each reading one dim
from each of its two inputs with bias -1, as in v6's SequenceMap.

Views handed to the adapter:
    chord_next      24  the answer (v6's view; the default)
    key_numeral     28  tonic + numeral: the adapter does the realization
    computed        62  everything the network computed
    full            86  the whole stream minus is_first

No trainable parameters; every weight is a non-persistent buffer.
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.chord_tracr_rule_model import (
    MINOR_PATTERNS, N_CHORDS, N_ROOTS, chord_index,
)
from models.rasp_compiled_chord_rule import (
    TOK_BASE, KEY_BASE, PH_BASE, PHN_BASE, CHORD_BASE, FIRST_BASE, N_POS,
)

NUMERALS = ('I', 'ii', 'IV', 'V')
N_NUMERALS = len(NUMERALS)

# Each progression is one numeral per bar of the 4-bar cycle.
PROGRESSIONS: dict[str, tuple[str, ...]] = {
    'I-IV-V-I': ('I', 'IV', 'V', 'I'),
    'I-ii-V-I': ('I', 'ii', 'V', 'I'),
}
DEFAULT_RULES = ('I-IV-V-I', 'I-ii-V-I')


def layout(n_rules: int) -> dict[str, int]:
    rule = FIRST_BASE + 1
    num = rule + n_rules
    return {'RULE_BASE': rule, 'NUM_BASE': num, 'D_MODEL': num + N_NUMERALS}


def build_views(n_rules: int) -> dict[str, list[tuple[int, int]]]:
    L = layout(n_rules)
    R = n_rules
    return {
        'chord_next':     [(CHORD_BASE, N_CHORDS)],
        'key_numeral':    [(KEY_BASE, N_CHORDS), (L['NUM_BASE'], N_NUMERALS)],
        'computed':       [(KEY_BASE, N_CHORDS), (PH_BASE, N_POS),
                           (PHN_BASE, N_POS), (CHORD_BASE, N_CHORDS),
                           (L['RULE_BASE'], R), (L['NUM_BASE'], N_NUMERALS)],
        'full':           [(TOK_BASE, N_CHORDS), (KEY_BASE, N_CHORDS),
                           (PH_BASE, N_POS), (PHN_BASE, N_POS),
                           (CHORD_BASE, N_CHORDS),
                           (L['RULE_BASE'], R), (L['NUM_BASE'], N_NUMERALS)],
    }


def _dims(spans: list[tuple[int, int]]) -> list[int]:
    return [b + i for b, n in spans for i in range(n)]


def build_prog(rules=DEFAULT_RULES) -> torch.Tensor:
    """(R, 4) PROG[rule, bar] -> numeral index."""
    return torch.tensor([[NUMERALS.index(n) for n in PROGRESSIONS[r]]
                         for r in rules], dtype=torch.long)


def build_real(minor_pattern: str = 'harmonic') -> torch.Tensor:
    """(24, 4) REAL[tonic chord, numeral] -> chord index."""
    v_minor = MINOR_PATTERNS[minor_pattern][2] == 1     # natural minor: v
    real = torch.zeros(N_CHORDS, N_NUMERALS, dtype=torch.long)
    for c in range(N_CHORDS):
        root, minor = c % N_ROOTS, c >= N_ROOTS
        real[c, NUMERALS.index('I')] = chord_index(root, minor)
        real[c, NUMERALS.index('IV')] = chord_index(root + 5, minor)
        real[c, NUMERALS.index('ii')] = chord_index(root + 2, True)
        real[c, NUMERALS.index('V')] = chord_index(root + 7, minor and v_minor)
    return real


def build_cadences(rules=DEFAULT_RULES, minor_pattern: str = 'harmonic') -> torch.Tensor:
    """(R, 24, 4) CADENCE[rule, tonic, bar] -> chord: REAL composed with PROG."""
    prog, real = build_prog(rules), build_real(minor_pattern)
    return real[:, prog].permute(1, 0, 2).contiguous()


class RaspCompiledProgressionRule(nn.Module):
    """One head and two MLPs: R progressions mixed under a fixed prior."""

    def __init__(
        self,
        rules:              tuple[str, ...] = DEFAULT_RULES,
        subbeats_per_chord: int   = 1,
        shift:              int   = 1,
        input_shift:        int   = 0,
        attn_scale:         float = 100.0,
        bos_beta:           float = 0.5,
        view:               str   = 'chord_next',
        key_select:         str   = 'first',
        minor_pattern:      str   = 'harmonic',
        rule_weights:       tuple[float, ...] | None = None,
    ):
        """Arguments are RaspCompiledChordRule's, plus the progressions and
        the prior over them (uniform when None)."""
        for r in rules:
            if r not in PROGRESSIONS:
                raise ValueError(f'unknown progression {r!r}; known: {sorted(PROGRESSIONS)}')
        if key_select not in ('phase0', 'first'):
            raise ValueError(f"key_select must be 'phase0' or 'first', got {key_select!r}")
        if minor_pattern not in MINOR_PATTERNS:
            raise ValueError(f'minor_pattern must be one of {sorted(MINOR_PATTERNS)}')
        super().__init__()
        self.rules = tuple(rules)
        self.n_rules = R = len(rules)
        L = layout(R)
        self.RULE_BASE, self.NUM_BASE = L['RULE_BASE'], L['NUM_BASE']
        if rule_weights is None:
            rule_weights = (1.0 / R,) * R
        if len(rule_weights) != R or abs(sum(rule_weights) - 1) > 1e-6 \
                or min(rule_weights) < 0:
            raise ValueError(f'rule_weights must be {R} non-negative numbers summing to 1')
        self.rule_weights = tuple(float(w) for w in rule_weights)
        self.views = build_views(R)
        if view not in self.views:
            raise ValueError(f'view must be one of {sorted(self.views)}, got {view!r}')
        self.subbeats_per_chord = int(subbeats_per_chord)
        self.shift = int(shift)
        self.input_shift = int(input_shift)
        self.attn_scale = attn_scale
        self.bos_beta = bos_beta
        self.view = view
        self.key_select = key_select
        self.minor_pattern = minor_pattern
        self.d_model = d = L['D_MODEL']
        self.rule_d_model = len(_dims(self.views[view]))
        self.first_index = -self.input_shift

        V = N_CHORDS
        prog, real = build_prog(rules), build_real(minor_pattern)
        self.register_buffer('prog', prog, persistent=False)
        self.register_buffer('real', real, persistent=False)
        self.register_buffer('cadences', build_cadences(rules, minor_pattern),
                             persistent=False)

        W_E = torch.zeros(V, d)
        W_E[:, TOK_BASE:TOK_BASE + V] = torch.eye(V)
        rule_prior = torch.zeros(d)
        rule_prior[self.RULE_BASE:self.RULE_BASE + R] = torch.tensor(self.rule_weights)
        self.register_buffer('W_E', W_E, persistent=False)
        self.register_buffer('rule_prior', rule_prior, persistent=False)

        W_phase = torch.zeros(N_POS, d)
        W_phase_next = torch.zeros(N_POS, d)
        for p in range(N_POS):
            W_phase[p, PH_BASE + p] = 1.0
            W_phase_next[p, PHN_BASE + p] = 1.0
        self.register_buffer('W_phase', W_phase, persistent=False)
        self.register_buffer('W_phase_next', W_phase_next, persistent=False)

        # --- attention: Select(...), Aggregate(tokens) -> tonic ------------
        W_Q = torch.zeros(d, d)
        W_K = torch.zeros(d, d)
        if key_select == 'phase0':
            for p in range(N_POS):
                W_Q[PH_BASE + 0, PH_BASE + p] = 1.0
                W_K[PH_BASE + p, PH_BASE + p] = 1.0
        else:
            for p in range(N_POS):
                W_Q[FIRST_BASE, PH_BASE + p] = 1.0
            W_K[FIRST_BASE, FIRST_BASE] = 1.0
        self.register_buffer('W_Q', W_Q, persistent=False)
        self.register_buffer('W_K', W_K, persistent=False)

        W_V = torch.zeros(d, d)
        W_O = torch.zeros(d, d)
        for i in range(V):
            W_V[KEY_BASE + i, TOK_BASE + i] = 1.0
            W_O[KEY_BASE + i, KEY_BASE + i] = 1.0
        self.register_buffer('W_V', W_V, persistent=False)
        self.register_buffer('W_O', W_O, persistent=False)

        # --- MLP 1: SequenceMap((rule, phase_next) -> numeral) --------------
        W1_in = torch.zeros(R * N_POS, d)
        W1_out = torch.zeros(d, R * N_POS)
        for r in range(R):
            for p in range(N_POS):
                n = r * N_POS + p
                W1_in[n, self.RULE_BASE + r] = 1.0
                W1_in[n, PHN_BASE + p] = 1.0
                W1_out[self.NUM_BASE + int(prog[r, p]), n] = 1.0
        self.register_buffer('W1_in', W1_in, persistent=False)
        self.register_buffer('b1_in', torch.full((R * N_POS,), -1.0), persistent=False)
        self.register_buffer('W1_out', W1_out, persistent=False)

        # --- MLP 2: SequenceMap((tonic, numeral) -> chord_next) -------------
        W2_in = torch.zeros(V * N_NUMERALS, d)
        W2_out = torch.zeros(d, V * N_NUMERALS)
        for c in range(V):
            for k in range(N_NUMERALS):
                n = c * N_NUMERALS + k
                W2_in[n, KEY_BASE + c] = 1.0
                W2_in[n, self.NUM_BASE + k] = 1.0
                W2_out[CHORD_BASE + int(real[c, k]), n] = 1.0
        self.register_buffer('W2_in', W2_in, persistent=False)
        self.register_buffer('b2_in', torch.full((V * N_NUMERALS,), -1.0), persistent=False)
        self.register_buffer('W2_out', W2_out, persistent=False)

        self.register_buffer('_view_dims', torch.tensor(_dims(self.views[view])),
                             persistent=False)

    # ------------------------------------------------------------------

    def view_dims(self, view: str) -> list[int]:
        if view not in self.views:
            raise ValueError(f'view must be one of {sorted(self.views)}, got {view!r}')
        return _dims(self.views[view])

    def phase_at(self, T: int, device, shift: int = 0) -> torch.Tensor:
        t = torch.arange(T, device=device) + shift
        return (t // self.subbeats_per_chord) % N_POS

    def first_marker(self, T: int, device) -> torch.Tensor:
        m = torch.zeros(T, self.d_model, device=device)
        if self.key_select == 'first' and 0 <= self.first_index < T:
            m[self.first_index, FIRST_BASE] = 1.0
        return m

    def rule_stream(self, B: int, T: int, device) -> torch.Tensor:
        """(1, T, d) the rule prior, from the first slot on (none before)."""
        out = self.rule_prior.to(device).expand(T, -1).clone()
        out[:max(0, self.first_index)] = 0.0
        return out.unsqueeze(0)

    def embed(self, idx: torch.Tensor) -> torch.Tensor:
        B, T, dev = idx.shape[0], idx.shape[1], idx.device
        return (self.W_E[idx]
                + self.rule_stream(B, T, dev)
                + self.W_phase[self.phase_at(T, dev, self.input_shift)].unsqueeze(0)
                + self.W_phase_next[
                      self.phase_at(T, dev, self.input_shift + self.shift)].unsqueeze(0)
                + self.first_marker(T, dev).unsqueeze(0))

    def attention(self, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[1]
        Q, K, V_ = x @ self.W_Q.t(), x @ self.W_K.t(), x @ self.W_V.t()
        scores = (Q @ K.transpose(-1, -2)) * self.attn_scale
        causal = torch.ones(T, T, device=x.device, dtype=torch.bool).tril()
        scores = scores.masked_fill(~causal, -1e30)
        bos = scores.new_full(scores.shape[:-1] + (1,), self.bos_beta * self.attn_scale)
        attn = F.softmax(torch.cat([bos, scores], dim=-1), dim=-1)[..., 1:]
        return x + (attn @ V_) @ self.W_O.t()

    def mlp_prog(self, x: torch.Tensor) -> torch.Tensor:
        return x + F.relu(x @ self.W1_in.t() + self.b1_in) @ self.W1_out.t()

    def mlp_real(self, x: torch.Tensor) -> torch.Tensor:
        return x + F.relu(x @ self.W2_in.t() + self.b2_in) @ self.W2_out.t()

    def run(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp_real(self.mlp_prog(self.attention(x)))

    def forward(self, idx: torch.Tensor, return_hidden: bool = False):
        """idx: (B, T) observed chords 0..23 -> chord_next (B, T, 24)."""
        h = self.run(self.embed(idx.long()))
        logits = h[:, :, CHORD_BASE:CHORD_BASE + N_CHORDS]
        return (logits, h) if return_hidden else logits

    def _select(self, h: torch.Tensor, view: str | None) -> torch.Tensor:
        dims = (self._view_dims if view is None
                else torch.tensor(self.view_dims(view), device=h.device))
        return h.index_select(-1, dims.to(h.device))

    def rule_hidden(self, idx: torch.Tensor, view: str | None = None) -> torch.Tensor:
        """(B, T, rule_d_model): the subspaces handed to the adapter."""
        _, h = self(idx, return_hidden=True)
        return self._select(h, view)

    def implied_stream(self, chord_0: torch.Tensor, T: int, device,
                       rule_id: torch.Tensor | None = None) -> torch.Tensor:
        """(B, T) a chord stream that follows progression rule_id (default 0)
        for tonic chord_0. Only the tonic is read from it: the rule model's
        output does not depend on which progression the stream plays."""
        if rule_id is None:
            rule_id = torch.zeros_like(chord_0)
        ph = self.phase_at(T, device, self.input_shift)
        cad = self.cadences.to(device)[rule_id.to(device).long(),
                                       chord_0.to(device).long()]   # (B, 4)
        return cad[:, ph]

    def build_rule_hidden_analytic(self, chord_0: torch.Tensor, T: int,
                                   device=None, view: str | None = None) -> torch.Tensor:
        """rule_hidden for a KNOWN tonic chord, by RUNNING the program on a
        stream that starts on it (v6's method and signature)."""
        device = device or chord_0.device
        h = self.run(self.embed(self.implied_stream(chord_0, T, device)))
        if self.input_shift < 0:
            h = h.clone()
            h[:, 0] = 0.0
        return self._select(h, view)

    def parameters(self, recurse=True):
        return iter([])

    def named_parameters(self, prefix='', recurse=True, remove_duplicate=True):
        return iter([])
