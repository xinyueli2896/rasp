"""
A compiled rule model over a SET of progressions that tracks which ones the
music is still following. No rule input; the input is v6's chord stream.

models/rasp_compiled_progression_rule.py mixes its progressions bar by bar
under a fixed prior. That is exact only while the progressions differ at one
bar. With I-IV-V-I and I-vi-ii-V it would allow I-IV-ii-I, which is neither.
This model conditions on what has been played in the current 4-bar cycle:

    tonic    = Aggregate(Select(is_first, is_first, ==), tokens)          head 1
    obs_num  = SequenceMap(REAL^-1, tonic, tokens)       at bar downbeats  MLP 1
    mismatch = SequenceMap(lambda n, p: [PROG[r][p] != n for r], obs_num, phase)
                                                                           MLP 2
    dead     = numerical Aggregate(Select(downbeats of the target's cycle,
                                          at or before q), mismatch)       head 2
    alive    = Map(lambda x: x == 0, dead)                                 MLP 3
    numeral  = SequenceMap(lambda S, p: mix of PROG[r][p] over r in S,
                           alive, phase_next)                              MLP 4
    chord    = SequenceMap(lambda c, n: REAL[c][n], tonic, numeral)        MLP 5

At bar 0 of every cycle all rules are alive and the next-chord output is the
prior mixture (uniform: 1/R per rule). Each bar played kills the rules it
contradicts; the prediction is the mixture over the rules still alive. If the
bars played contradict every rule (noise in real data), it falls back to the
prior. Rules restart every cycle, so a song can change progression between
cycles.

With I-IV-V-I and I-ii-V-I alone this gives exactly the output of
RaspCompiledProgressionRule (tested): they differ only at bar 1, so
knowing bar 1 never changes a later prediction within the cycle.

Numerals: I, ii, IV, V, vi.
    REAL[c][vi] = root+9 minor in major (Am in C), root+8 major in minor
                  (VI: F in A minor); the rest as in the progression module.

Positional subspaces (constant-folded Maps of indices, as phase is in v6):
    downbeat   1      the slot holds a bar's first subbeat
    db_cycle   NC     one-hot cycle id, on downbeat slots only (head-2 keys)
    tgt_cycle  NC     one-hot cycle id of the beat being predicted (queries)
NC = max_seq_len // (4 * subbeats_per_chord) + 2.

What the adapter reads is unchanged: chord_next, 24 wide, at v6's dims 56-79.
No trainable parameters.
"""
from __future__ import annotations

import itertools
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

NUMERALS = ('I', 'ii', 'IV', 'V', 'vi')
N_NUM = len(NUMERALS)

PROGRESSIONS: dict[str, tuple[str, ...]] = {
    'I-IV-V-I': ('I', 'IV', 'V', 'I'),
    'I-ii-V-I': ('I', 'ii', 'V', 'I'),
    'I-vi-ii-V': ('I', 'vi', 'ii', 'V'),
    'I-vi-IV-V': ('I', 'vi', 'IV', 'V'),
}
DEFAULT_RULES = ('I-IV-V-I', 'I-ii-V-I', 'I-vi-ii-V')


def build_prog(rules) -> torch.Tensor:
    return torch.tensor([[NUMERALS.index(n) for n in PROGRESSIONS[r]] for r in rules],
                        dtype=torch.long)


def build_real(minor_pattern: str = 'harmonic') -> torch.Tensor:
    """(24, 5) REAL[tonic chord, numeral] -> chord index."""
    v_minor = MINOR_PATTERNS[minor_pattern][2] == 1
    real = torch.zeros(N_CHORDS, N_NUM, dtype=torch.long)
    for c in range(N_CHORDS):
        r, m = c % N_ROOTS, c >= N_ROOTS
        real[c, 0] = chord_index(r, m)                       # I / i
        real[c, 1] = chord_index(r + 2, True)                # ii (ii° by its third)
        real[c, 2] = chord_index(r + 5, m)                   # IV / iv
        real[c, 3] = chord_index(r + 7, m and v_minor)       # V
        real[c, 4] = chord_index(r + 8, False) if m else chord_index(r + 9, True)  # VI / vi
    return real


def _same(a: int, b: int, match: str) -> bool:
    return a == b if match == 'chord' else a % N_ROOTS == b % N_ROOTS


def alive_rules(tonic: int, played: list[int], prog, real, match: str = 'chord') -> list[int]:
    """Rules whose bars 0..len(played)-1 are the chords `played`; all rules
    when none fits (the fallback)."""
    R = prog.shape[0]
    alive = [r for r in range(R)
             if all(_same(int(real[tonic, prog[r, b]]), int(ch), match)
                    for b, ch in enumerate(played))]
    return alive or list(range(R))


def reference_next(tonic: int, played: list[int], target_bar: int, prog, real,
                   weights, match: str = 'chord') -> torch.Tensor:
    """Plain-Python statement of the rule: (24,) next-chord distribution for
    the bar `target_bar` of a cycle whose earlier bars played `played`."""
    alive = alive_rules(tonic, played, prog, real, match)
    z = sum(weights[r] for r in alive)
    out = torch.zeros(N_CHORDS)
    for r in alive:
        out[real[tonic, prog[r, target_bar]]] += weights[r] / z
    return out


class RaspCompiledRuleSet(nn.Module):
    """Two heads and five lookup MLPs: a set of progressions, tracked."""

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
        max_seq_len:        int   = 1024,
        match:              str   = 'chord',
    ):
        """match: how a played bar is compared with a rule's bar. 'chord'
        needs the exact triad; 'root' only its root, which already tells the
        progressions apart (I 0, ii 2, IV 5, V 7, vi 9 / VI 8 semitones above
        the tonic) and does not depend on reading the bar's third -- the
        choice for generation, where the bar is still being written."""
        super().__init__()
        if match not in ('chord', 'root'):
            raise ValueError(f"match must be 'chord' or 'root', got {match!r}")
        self.match = match
        for r in rules:
            if r not in PROGRESSIONS:
                raise ValueError(f'unknown progression {r!r}; known: {sorted(PROGRESSIONS)}')
        if key_select not in ('phase0', 'first'):
            raise ValueError(f"key_select must be 'phase0' or 'first', got {key_select!r}")
        R = len(rules)
        if rule_weights is None:
            rule_weights = (1.0 / R,) * R
        if len(rule_weights) != R or min(rule_weights) < 0 or abs(sum(rule_weights) - 1) > 1e-6:
            raise ValueError(f'rule_weights must be {R} non-negative numbers summing to 1')
        self.rules, self.n_rules = tuple(rules), R
        self.rule_weights = tuple(float(w) for w in rule_weights)
        self.subbeats_per_chord = spc = int(subbeats_per_chord)
        self.shift, self.input_shift = int(shift), int(input_shift)
        self.attn_scale, self.bos_beta = attn_scale, bos_beta
        self.key_select, self.minor_pattern = key_select, minor_pattern
        self.max_seq_len = int(max_seq_len)
        self.first_index = -self.input_shift
        NC = self.n_cycles = self.max_seq_len // (N_POS * spc) + 2

        # --- residual layout: v6's 0-80, then this model's blocks ----------
        b = FIRST_BASE + 1
        blocks = {}
        for name, n in (('DB', 1), ('DBCYC', NC), ('TGTCYC', NC), ('OBS', N_NUM),
                        ('MIS', R), ('DEAD', R), ('ALIVE', R), ('NUM', N_NUM)):
            blocks[name] = b
            b += n
        self.B = blocks
        self.d_model = d = b
        self.views = {
            'chord_next':  [(CHORD_BASE, N_CHORDS)],
            'key_numeral': [(KEY_BASE, N_CHORDS), (blocks['NUM'], N_NUM)],
            'key_alive':   [(KEY_BASE, N_CHORDS), (blocks['ALIVE'], R), (PHN_BASE, N_POS)],
            'computed':    [(KEY_BASE, N_CHORDS), (PH_BASE, N_POS), (PHN_BASE, N_POS),
                            (CHORD_BASE, N_CHORDS), (blocks['OBS'], N_NUM),
                            (blocks['MIS'], R), (blocks['DEAD'], R),
                            (blocks['ALIVE'], R), (blocks['NUM'], N_NUM)],
        }
        if view not in self.views:
            raise ValueError(f'view must be one of {sorted(self.views)}, got {view!r}')
        self.view = view
        self.rule_d_model = len(self.view_dims(view))

        prog, real = build_prog(rules), build_real(minor_pattern)
        self.register_buffer('prog', prog, persistent=False)
        self.register_buffer('real', real, persistent=False)
        V = N_CHORDS

        def buf(name, t):
            self.register_buffer(name, t, persistent=False)

        W_E = torch.zeros(V, d)
        W_E[:, TOK_BASE:TOK_BASE + V] = torch.eye(V)
        buf('W_E', W_E)

        # --- head 1: tonic (v6's head) --------------------------------------
        Q1, K1 = torch.zeros(d, d), torch.zeros(d, d)
        if key_select == 'phase0':
            for p in range(N_POS):
                Q1[PH_BASE + 0, PH_BASE + p] = 1.0
                K1[PH_BASE + p, PH_BASE + p] = 1.0
        else:
            for p in range(N_POS):
                Q1[FIRST_BASE, PH_BASE + p] = 1.0
            K1[FIRST_BASE, FIRST_BASE] = 1.0
        OV1 = torch.zeros(d, d)
        for i in range(V):
            OV1[KEY_BASE + i, TOK_BASE + i] = 1.0
        buf('Q1', Q1); buf('K1', K1); buf('OV1', OV1)

        # --- MLP 1: obs numeral = REAL^-1(tonic, token), at downbeats --------
        rows, outs = [], []
        for c in range(V):
            for n in range(N_NUM):
                ch = int(real[c, n])
                toks = ([ch] if match == 'chord' else
                        [chord_index(ch % N_ROOTS, False), chord_index(ch % N_ROOTS, True)])
                for x in toks:
                    w = torch.zeros(d)
                    w[KEY_BASE + c] = w[TOK_BASE + x] = w[blocks['DB']] = 1.0
                    o = torch.zeros(d)
                    o[blocks['OBS'] + n] = 1.0
                    rows.append((w, -2.0)); outs.append(o)
        self._mlp('M1', rows, outs)

        # --- MLP 2: mismatch_r = downbeat AND obs != PROG[r][phase] ----------
        rows, outs = [], []
        for p in range(N_POS):
            for n in range(N_NUM):
                w = torch.zeros(d)
                w[PH_BASE + p] = w[blocks['OBS'] + n] = 1.0
                o = torch.zeros(d)
                for r in range(R):
                    if int(prog[r, p]) != n:
                        o[blocks['MIS'] + r] = 1.0
                rows.append((w, -1.0)); outs.append(o)
        # a downbeat chord that is no numeral of this key contradicts every rule
        w = torch.zeros(d)
        w[blocks['DB']] = 1.0
        w[blocks['OBS']:blocks['OBS'] + N_NUM] = -1.0
        o = torch.zeros(d)
        o[blocks['MIS']:blocks['MIS'] + R] = 1.0
        rows.append((w, 0.0)); outs.append(o)
        self._mlp('M2', rows, outs)

        # --- head 2: dead_r = mean mismatch over this cycle's played bars ----
        Q2, K2 = torch.zeros(d, d), torch.zeros(d, d)
        for c in range(NC):
            Q2[blocks['TGTCYC'] + c, blocks['TGTCYC'] + c] = 1.0
            K2[blocks['TGTCYC'] + c, blocks['DBCYC'] + c] = 1.0
        OV2 = torch.zeros(d, d)
        for r in range(R):
            OV2[blocks['DEAD'] + r, blocks['MIS'] + r] = 1.0
        buf('Q2', Q2); buf('K2', K2); buf('OV2', OV2)

        # --- MLP 3: alive_r = [dead_r == 0] ----------------------------------
        # dead_r is a mean over at most 4 bars, so it is 0 or >= 1/4; the
        # discretising MLP ReLU(1 - 4 dead) is exact on those values. It only
        # fires where a prediction is made (phase_next is set).
        rows, outs = [], []
        for r in range(R):
            w = torch.zeros(d)
            w[blocks['DEAD'] + r] = -4.0
            w[PHN_BASE:PHN_BASE + N_POS] = 1.0
            o = torch.zeros(d)
            o[blocks['ALIVE'] + r] = 1.0
            rows.append((w, 0.0)); outs.append(o)
        self._mlp('M3', rows, outs)

        # --- MLP 4: (alive set S, phase_next) -> numeral mixture -------------
        # One neuron per (S, p); it fires iff exactly the rules in S are alive.
        # The empty set falls back to all rules.
        rows, outs = [], []
        for bits in itertools.product((0, 1), repeat=R):
            S = [r for r in range(R) if bits[r]]
            mix_over = S or list(range(R))
            z = sum(self.rule_weights[r] for r in mix_over)
            for p in range(N_POS):
                w = torch.zeros(d)
                for r in range(R):
                    w[blocks['ALIVE'] + r] = 1.0 if bits[r] else -1.0
                w[PHN_BASE + p] = 1.0
                o = torch.zeros(d)
                for r in mix_over:
                    o[blocks['NUM'] + int(prog[r, p])] += self.rule_weights[r] / z
                rows.append((w, -float(len(S)))); outs.append(o)
        self._mlp('M4', rows, outs)

        # --- MLP 5: (tonic, numeral) -> chord_next ---------------------------
        # Numeral weights are fractions w; ReLU(tonic + w - 1) = w passes them.
        rows, outs = [], []
        for c in range(V):
            for n in range(N_NUM):
                w = torch.zeros(d)
                w[KEY_BASE + c] = w[blocks['NUM'] + n] = 1.0
                o = torch.zeros(d)
                o[CHORD_BASE + int(real[c, n])] = 1.0
                rows.append((w, -1.0)); outs.append(o)
        self._mlp('M5', rows, outs)

        buf('_view_dims', torch.tensor(self.view_dims(view)))

    def _mlp(self, name, rows, outs):
        self.register_buffer(f'{name}_in', torch.stack([w for w, _ in rows]), persistent=False)
        self.register_buffer(f'{name}_b', torch.tensor([b for _, b in rows]), persistent=False)
        self.register_buffer(f'{name}_out', torch.stack(outs, dim=1), persistent=False)

    def _apply_mlp(self, name, x):
        W_in, b, W_out = (getattr(self, f'{name}_in'), getattr(self, f'{name}_b'),
                          getattr(self, f'{name}_out'))
        return x + F.relu(x @ W_in.t() + b) @ W_out.t()

    # ------------------------------------------------------------------

    def view_dims(self, view: str) -> list[int]:
        return [b + i for b, n in self.views[view] for i in range(n)]

    def positional(self, T: int, device) -> torch.Tensor:
        """(T, d) every constant-folded Map of indices."""
        spc, B = self.subbeats_per_chord, self.B
        if T > self.max_seq_len:
            raise ValueError(f'T={T} exceeds max_seq_len={self.max_seq_len}')
        beat = torch.arange(T, device=device) + self.input_shift
        tgt = beat + self.shift
        pos = torch.zeros(T, self.d_model, device=device)
        ar = torch.arange(T, device=device)
        pos[ar, PH_BASE + (beat // spc) % N_POS] = 1.0
        pos[ar, PHN_BASE + (tgt // spc) % N_POS] = 1.0
        if self.key_select == 'first' and 0 <= self.first_index < T:
            pos[self.first_index, FIRST_BASE] = 1.0
        db = (beat >= 0) & (beat % spc == 0)
        pos[db, B['DB']] = 1.0
        pos[ar[db], B['DBCYC'] + (beat[db] // spc) // N_POS] = 1.0
        ok = tgt >= 0
        pos[ar[ok], B['TGTCYC'] + (tgt[ok] // spc) // N_POS] = 1.0
        return pos

    def embed(self, idx: torch.Tensor) -> torch.Tensor:
        return self.W_E[idx] + self.positional(idx.shape[1], idx.device).unsqueeze(0)

    def _head(self, x, Q, K, OV):
        T = x.shape[1]
        scores = ((x @ Q.t()) @ (x @ K.t()).transpose(-1, -2)) * self.attn_scale
        causal = torch.ones(T, T, device=x.device, dtype=torch.bool).tril()
        scores = scores.masked_fill(~causal, -1e30)
        bos = scores.new_full(scores.shape[:-1] + (1,), self.bos_beta * self.attn_scale)
        attn = F.softmax(torch.cat([bos, scores], dim=-1), dim=-1)[..., 1:]
        return x + attn @ (x @ OV.t())

    def run(self, x: torch.Tensor) -> torch.Tensor:
        x = self._head(x, self.Q1, self.K1, self.OV1)
        x = self._apply_mlp('M1', x)
        x = self._apply_mlp('M2', x)
        x = self._head(x, self.Q2, self.K2, self.OV2)
        for name in ('M3', 'M4', 'M5'):
            x = self._apply_mlp(name, x)
        return x

    def forward(self, idx: torch.Tensor, return_hidden: bool = False):
        """idx: (B, T) observed chords 0..23 -> chord_next (B, T, 24)."""
        h = self.run(self.embed(idx.long()))
        out = h[:, :, CHORD_BASE:CHORD_BASE + N_CHORDS]
        return (out, h) if return_hidden else out

    def rule_hidden(self, idx: torch.Tensor, view: str | None = None) -> torch.Tensor:
        _, h = self(idx, return_hidden=True)
        dims = self._view_dims if view is None else torch.tensor(self.view_dims(view))
        return h.index_select(-1, dims.to(h.device))

    def stream_for(self, chord_0: torch.Tensor, rule_id: torch.Tensor, T: int,
                   device) -> torch.Tensor:
        """(B, T) the observed stream of a song on tonic chord_0 that plays
        progression rule_id, at the stream's own alignment. For tests and for
        rebuilding the stream at generation; the model never sees rule_id."""
        spc = self.subbeats_per_chord
        beat = (torch.arange(T, device=device) + self.input_shift).clamp(min=0)
        bar = (beat // spc) % N_POS
        num = self.prog.to(device)[rule_id.to(device).long()][:, bar]          # (B, T)
        return self.real.to(device)[chord_0.to(device).long()[:, None], num]

    def parameters(self, recurse=True):
        return iter([])

    def named_parameters(self, prefix='', recurse=True, remove_duplicate=True):
        return iter([])
