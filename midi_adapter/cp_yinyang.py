"""
CP-Transformer Yin-Yang adapter for rule-conditioned bass generation.

Architecture
------------
  BassTracrRuleModel  (models/bass_tracr_rule_model.py)
    Zero-parameter analytical model. Reads starting pitch class from the
    first beat of the sequence (x = pc[0]) and encodes:
      hidden[t] = one-hot((x + OFFSETS[t%4]) % 12) + pos_encoding[t%4]
    i.e. the CURRENT pitch class at position t.
    OFFSETS = [0, 5, 7, 0]  — same I-IV-V-I rule as the integer experiment.
    No chord tokens needed; the key is read directly from the generated sequence.

  CPYinyangCrossAttention
    Cross-attention from beat-level AR hidden states to rule hidden states.
    Causal mask: beat t may attend to rule_hidden[0..t].
    At step t the adapter sees hidden[t] = predicted next pitch class → t+1.

  CPYinyangTransformer  (wraps RoFormerSymbolicTransformer)
    Pretrained CP transformer with adapter injected every n_skip global layers.
    The base model is frozen; only yinyang_attn adapters are trained.

    forward(x)
      x : (B, seq_len, subseq_len)  preprocessed CP tokens
      Pitch classes extracted from x[:, :, 1] % 128 % 12 to build rule_hidden.

    global_sampling(x, ...)
      Autoregressive sampling. Starting pitch class read from x[:, 0, 1].
      rule_hidden[t] = embed(key + OFFSETS[t%4]) + pos[t%4]. The adapter learns
      to attend rule_hidden[0] (= embed(key)) and uses query position encoding
      to derive the next note — routing that generalises to unseen keys.
"""

from __future__ import annotations

import math
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.bass_tracr_rule_model import BassTracrRuleModel, TRACR_D_MODEL
from models.chord_tracr_rule_model import ChordTracrRuleModel, chord_index
# The duration table the CP representation is quantised onto; the chord
# extractor weights a bar's notes by it, as the data prep does.
from midi_adapter.generate_synthetic_bass import DURATION_TEMPLATES
from models.rasp_compiled_rule     import RaspCompiledRule
from models.rasp_compiled_chord_rule import RaspCompiledChordRule
from models.rasp_compiled_rule_set import RaspCompiledRuleSet
from models.ar_state_encoder       import ARStateRuleEncoder


# ---------------------------------------------------------------------------
# LoRA wrapper for nn.Linear
# ---------------------------------------------------------------------------

class LoRALinear(nn.Module):
    """Drop-in replacement for a frozen nn.Linear with a low-rank update.

    output = W_frozen @ x  +  (B @ A @ x) * scale
    Only A and B are trainable. scale = lora_alpha / rank.
    """

    def __init__(self, linear: nn.Linear, rank: int, alpha: float | None = None):
        super().__init__()
        d_out, d_in = linear.weight.shape
        self.linear = linear                          # kept frozen by caller
        self.lora_A = nn.Parameter(torch.randn(rank, d_in) * 0.02)
        self.lora_B = nn.Parameter(torch.zeros(d_out, rank))
        self.scale  = (alpha if alpha is not None else float(rank)) / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale


# ---------------------------------------------------------------------------
# Learned rule-input encoder  (encoder-injected variant)
# ---------------------------------------------------------------------------

class BassRuleInputEncoder(nn.Module):
    """
    Replaces the frozen one-hot W_E[pc] lookup in BassTracrRuleModel with a
    learned embedding, keeping W_pos frozen.

    Standard analytical rule:
        rule_hidden[t] = W_E[(key + OFFSETS[t%4]) % 12]  +  W_pos[t%4]
                       = one_hot(cur_pc)                  +  pos_embed   (16-dim)

    Encoder-injected:
        rule_hidden[t] = encoder(cur_pc)  +  W_pos[t%4]
                         ^^^^^^^^^^^^^^
                         learned dense embedding instead of one-hot

    The learned embedding can generalise to unseen keys because all 12 pitch
    classes appear during training as intermediate notes in other keys' cycles.
    The cross-attention's k_proj/v_proj also benefit from a smoother input
    representation compared to sparse one-hots.
    """

    def __init__(self, n_pitches: int = 12):
        super().__init__()
        self.embedding = nn.Embedding(n_pitches, n_pitches)
        nn.init.xavier_uniform_(self.embedding.weight)

    def forward(self, pc: torch.Tensor) -> torch.Tensor:
        return self.embedding(pc)   # (B, T, n_pitches)


class BassTokMlpEncoder(nn.Module):
    """
    Token-only MLP encoder: one_hot(pc, 12) → Linear(12→64) → ReLU → Linear(64→rule_d_model).
    No positional information — only the pitch class token is used as input.
    W_pos is still added in _encoder_injected_rule_hidden, keeping positional
    information in the frozen part of the residual stream.
    """

    def __init__(self, n_pitches: int = 12, hidden: int = 64):
        super().__init__()
        self.n_pitches = n_pitches
        self.fc1 = nn.Linear(n_pitches, hidden)
        self.fc2 = nn.Linear(hidden, n_pitches)

    def forward(self, pc: torch.Tensor) -> torch.Tensor:
        x = F.one_hot(pc, num_classes=self.n_pitches).float()
        return self.fc2(F.relu(self.fc1(x)))   # (B, T, n_pitches)


# ---------------------------------------------------------------------------
# Cross-attention with bar-aligned causal mask
# ---------------------------------------------------------------------------

class CPYinyangCrossAttention(nn.Module):
    """
    Query  : beat-level AR hidden states  (B, T_beat, d_model)
    Key/Val: beat-level rule hidden states (B, T_beat, rule_d_model)

    Q and K are in the same index space (one entry per beat), so a single
    positional encoding covers both and the causal mask is a plain lower
    triangular: beat t may attend to beats 0..t.
    """

    def __init__(
        self,
        d_model:      int,
        rule_d_model: int,
        embed_dim:    int,
        n_heads:      int   = 8,
        dropout:      float = 0.1,
        max_beats:    int   = 512,
        strict_causal: bool = False,
        gate_init:    float = 0.0,
    ):
        super().__init__()
        # Saved as a buffer so a checkpoint carries its own masking rule --
        # rebuilding with the wrong one changes no shape and would otherwise
        # pass silently, the same trap n_skip had.
        self.register_buffer('strict_causal',
                             torch.tensor(bool(strict_causal)))
        assert embed_dim % n_heads == 0
        self.n_heads  = n_heads
        self.head_dim = embed_dim // n_heads
        self.embed_dim = embed_dim

        self.q_proj   = nn.Linear(d_model,      embed_dim)
        self.k_proj   = nn.Linear(rule_d_model, embed_dim)
        self.v_proj   = nn.Linear(rule_d_model, embed_dim)
        self.out_proj = nn.Linear(embed_dim,    d_model)
        # Zero by default: the adapter contributes NOTHING at step 0 and grows
        # in, the standard discipline for an adapter's residual branch and the
        # same convention as lora_B = zeros below. Starting at 1.0 meant a
        # randomly-initialised cross-attention wrote at full strength into a
        # host that, in the frozen stem, cannot compensate.
        self.gate      = nn.Parameter(torch.full((1,), float(gate_init)))
        self.attn_drop = nn.Dropout(dropout)

        # Single sinusoidal PE shared by Q and K (same beat index space)
        pe  = torch.zeros(max_beats, embed_dim)
        pos = torch.arange(max_beats).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, embed_dim, 2).float() * (-math.log(10000.0) / embed_dim))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))   # (1, max_beats, embed_dim)

        for m in [self.q_proj, self.k_proj, self.v_proj, self.out_proj]:
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(
        self,
        ar_hidden:   torch.Tensor,   # (B, T_q, d_model)
        rule_hidden: torch.Tensor,   # (B, T_k, rule_d_model)
        sub_offset:  int = 0,        # absolute beat index of ar_hidden[:, 0, :]
        key_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """key_positions gives the absolute beat index of each key row.

        None means one key per beat at its own index, which is the per-beat
        rule rate and the original behaviour. A per-BAR rate passes the beat
        index of each bar's key instead, so queries and keys stay on one axis
        and the causal mask keeps its meaning.
        """
        B, T_q, _ = ar_hidden.shape
        _, T_k, _ = rule_hidden.shape
        if key_positions is None:
            key_positions = torch.arange(T_k, device=ar_hidden.device)

        Q = self.q_proj(ar_hidden)   + self.pe[:, sub_offset:sub_offset + T_q, :]
        K = self.k_proj(rule_hidden) + self.pe[:, key_positions, :]
        V = self.v_proj(rule_hidden)

        Q = Q.view(B, T_q, self.n_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, T_k, self.n_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, T_k, self.n_heads, self.head_dim).transpose(1, 2)

        scores = (Q @ K.transpose(-2, -1)) / (self.head_dim ** 0.5)  # (B, H, T_q, T_k)

        # Causal mask over the rule stream.
        #   strict_causal=False (default): j <= t. rule_hidden[t] is the rule's
        #     prediction FOR beat t, computed from the key and position and
        #     independent of beat t itself, so this leaks nothing and is the
        #     only row carrying the answer for the step being produced.
        #   strict_causal=True: j < t. The newest visible row is the prediction
        #     for beat t-1, so the answer for beat t is NOT handed over. Under
        #     a period-4 rule it is still reachable at j = t-4, which carries
        #     the same phase and therefore the same root -- but only once
        #     t-4 is a valid, non-zero row, so the first few generated beats
        #     have no same-phase reference at all.
        abs_q = torch.arange(sub_offset, sub_offset + T_q, device=ar_hidden.device)
        k_rng = key_positions
        causal = (abs_q.unsqueeze(1) > k_rng.unsqueeze(0)
                  if bool(self.strict_causal)
                  else abs_q.unsqueeze(1) >= k_rng.unsqueeze(0))       # (T_q, T_k)
        # A query with NO visible key (t=0 under strict_causal) would softmax
        # over all -inf and produce NaN. Let it attend freely so the softmax is
        # finite, then zero its contribution: nothing is visible, so the
        # adapter has nothing to say about that position.
        no_key = ~causal.any(dim=-1)                                   # (T_q,)
        causal = causal | no_key.unsqueeze(1)
        scores = scores.masked_fill(~causal.unsqueeze(0).unsqueeze(0), float('-inf'))

        attn = self.attn_drop(F.softmax(scores, dim=-1))
        out  = (attn @ V).transpose(1, 2).contiguous().view(B, T_q, self.embed_dim)
        out  = self.out_proj(out) * self.gate
        return out.masked_fill(no_key.view(1, T_q, 1), 0.0)


# ---------------------------------------------------------------------------
# Yin-Yang CP transformer
# ---------------------------------------------------------------------------

class CPYinyangTransformer(nn.Module):
    """
    Wraps a pretrained RoFormerSymbolicTransformer and adds rule-conditioned
    Yin-Yang cross-attention adapters.

    Only yinyang_attn adapters are trainable; everything else is frozen.
    The rule model is the analytical BassTracrRuleModel (zero parameters).

    Parameters
    ----------
    base_model   : pretrained RoFormerSymbolicTransformer instance
    adapter_rank : embed_dim for cross-attention projections
    n_skip       : inject adapter every n_skip global transformer layers
    """

    def __init__(
        self,
        base_model,
        adapter_rank:     int  = 256,
        n_skip:           int  = 4,
        lora_rank:        int  = 0,
        bidirectional:    bool = False,
        encoder_injected: bool = False,
        encoder_type:     str  = 'embedding',
        rule_mode:        str  = 'current',
        rule_view:        str  = 'key_phase',
        rule_input:       str  = 'tokens',     # 'tokens' | 'ar_state'
        rule_enc_type:    str  = 'mlp',        # 'linear' | 'mlp'
        rule_enc_hidden:  int  = 64,
        rule_key_select:  str  = 'phase0',
        rule_subbeats_per_chord: int = 1,
        chord_minor_pattern:     str = 'harmonic',
        rule_rate:        str  = 'beat',       # 'beat' | 'bar'
        strict_causal:    bool = False,
        gate_init:        float = 0.0,
        freeze_base_eval: bool = False,
    ):
        assert not (bidirectional and encoder_injected), \
            "bidirectional and encoder_injected are mutually exclusive"
        assert not (encoder_injected and rule_mode != 'current'), \
            "encoder_injected only supported with rule_mode='current'"
        assert rule_mode != 'compiled' or not bidirectional, \
            "rule_mode='compiled' and --bidirectional are mutually exclusive"
        assert encoder_type in ('embedding', 'token_mlp'), \
            f"encoder_type must be 'embedding' or 'token_mlp', got {encoder_type!r}"
        super().__init__()
        self.base             = base_model
        self.n_skip           = n_skip
        self.lora_rank        = lora_rank
        self.freeze_base_eval = freeze_base_eval
        # Persistent, so a checkpoint records the rule model it was trained
        # against. subbeats_per_chord changes no tensor shape, so a wrong
        # rebuild loads every weight cleanly and silently swaps the rule --
        # which is exactly what happened to the first latent-rule tables.
        self.register_buffer('rule_subbeats_per_chord',
                             torch.tensor(int(rule_subbeats_per_chord)))
        self.register_buffer('rule_key_select_first',
                             torch.tensor(rule_key_select == 'first'))
        # 'bar' hands the adapter one key per BAR instead of one per beat.
        # rule_hidden[t] carries the root of bar t//spc, so within a bar the
        # rows are identical in content and only their positions differ --
        # the per-beat stream is the same hint repeated spc times.
        if rule_rate not in ('beat', 'bar'):
            raise ValueError(f"rule_rate must be 'beat' or 'bar', got {rule_rate!r}")
        self.register_buffer('rule_rate_bar',
                             torch.tensor(rule_rate == 'bar'))
        self.bidirectional    = bidirectional
        self.encoder_injected = encoder_injected

        # Freeze everything in the base model
        for p in self.base.parameters():
            p.requires_grad_(False)

        # Optionally inject LoRA into every attention layer of the base model
        if lora_rank > 0:
            for layer in self.base.model.layer:
                sa = layer.attention.self
                sa.query = LoRALinear(sa.query, lora_rank)
                sa.value = LoRALinear(sa.value, lora_rank)

        n_layers = len(self.base.model.layer)
        assert n_layers % n_skip == 0, \
            f"n_global_layers ({n_layers}) must be divisible by n_skip ({n_skip})"
        n_adapters = n_layers // n_skip

        # Frozen rule model — zero trainable parameters (unused when bidirectional).
        # 'compiled' is the full TracR compilation: the attention head retrieves
        # the key and an MLP computes the root, so the rule lives in the weights.
        # rule_view then picks which subspaces become rule_hidden.
        self.rule_mode = rule_mode
        self.rule_view = rule_view
        if rule_mode == 'compiled':
            # input_shift=-1: the CP stack shifts its stream by one before the
            # global blocks (h = cat([sos, h[:-1]])), so the adapter at index t
            # produces BEAT t while its state encodes beat t-1. The rule model
            # is fed the same shifted view, which keeps it causal, and its
            # SequenceMap then emits the root for beat t -- the beat the
            # adapter is about to influence.
            # subbeats_per_chord>1: the root is held for that many beats, so
            # phase_at divides before the modulo and a cycle spans
            # 4*subbeats_per_chord positions. Required for --cycle_unit bar.
            self.rule_model = RaspCompiledRule(
                subbeats_per_chord=rule_subbeats_per_chord,
                shift=1, input_shift=-1,
                view=rule_view, key_select=rule_key_select)
        elif rule_mode == 'chord_compiled':
            # v6 built like v5: the same compiled RASP program as 'compiled'
            # -- an attention head retrieves the tonic from the observed
            # token stream and an MLP SequenceMap computes the next chord --
            # over the 24 triads instead of the 12 pitch classes. Same
            # alignment as v5 (input_shift=-1, shift=1) and the same views,
            # with chord_next standing in for root_next.
            self.rule_model = RaspCompiledChordRule(
                subbeats_per_chord=rule_subbeats_per_chord,
                shift=1, input_shift=-1,
                view=('chord_next' if rule_view in ('root_next', 'chord_next')
                      else rule_view),
                key_select=rule_key_select,
                minor_pattern=chord_minor_pattern)
        elif rule_mode == 'ruleset_compiled':
            # v7: the compiled rule SET (models/rasp_compiled_rule_set.py):
            # I-IV-V-I, I-ii-V-I, I-vi-ii-V, chosen anew each 4-bar cycle.
            # Same input and alignment as chord_compiled -- the observed
            # chord stream shifted by one -- but the output now depends on
            # the bars already played in the cycle (the progressions they
            # rule out), not on the tonic alone. Played bars are matched by
            # ROOT, which tells the three apart and does not depend on
            # reading a third from a bar that is still being generated.
            self.rule_model = RaspCompiledRuleSet(
                subbeats_per_chord=rule_subbeats_per_chord,
                shift=1, input_shift=-1,
                view=('chord_next' if rule_view in ('root_next', 'chord_next')
                      else rule_view),
                key_select=rule_key_select,
                minor_pattern=chord_minor_pattern,
                match='root', max_seq_len=4096)
        elif rule_mode.startswith('chord'):
            # v6: the rule is a cadence over the 24 triads, not a sequence of
            # roots. The adapter holds the rule model and reads its residual
            # stream; it never recomputes the rule itself. rule_mode is
            # 'chord' (period4) or 'chord_<layout>' for another layout.
            layout = rule_mode.split('_', 1)[1] if '_' in rule_mode else 'period4'
            # Same alignment v4/v5 trained under (--rule_mode compiled
            # --rule_view root_next): a bar spans subbeats_per_chord positions,
            # input_shift=-1 because the CP stack shifts its stream by one
            # before the global blocks, shift=1 so the rule emits for the beat
            # the adapter is about to influence, and only the next-chord block
            # is exposed -- the analogue of root_next.
            self.rule_model = ChordTracrRuleModel(
                rule_mode=layout, minor_pattern=chord_minor_pattern,
                subbeats_per_chord=rule_subbeats_per_chord,
                shift=1, input_shift=-1,
                view=('chord_next' if rule_view in ('root_next', 'chord_next')
                      else 'all'))
        else:
            self.rule_model = BassTracrRuleModel(rule_mode=rule_mode)
        # BassRaspCompiled.d_model is the full stream (44); rule_d_model is the
        # width of the selected view, which is what the adapter actually reads.
        rule_width = getattr(self.rule_model, 'rule_d_model',
                             self.rule_model.d_model)

        # No-rule-input variant: nothing external reaches the rule model. The
        # host's own pre-block state -- cat([sos, local_encode(x)[:-1]]), which
        # at index t encodes BEAT t-1, matching the rule model's input_shift=-1
        # -- is encoded into the rule model's token subspace instead.
        self.rule_input = rule_input
        if rule_input == 'ar_state':
            if rule_mode != 'compiled':
                raise ValueError("rule_input='ar_state' requires rule_mode='compiled'")
            if bidirectional or encoder_injected:
                raise ValueError("rule_input='ar_state' is exclusive with "
                                 "--bidirectional and --encoder_injected")
            self.rule_input_encoder = ARStateRuleEncoder(
                d_model      = self.base.hidden_size,
                vocab_size   = 12,
                encoder_type = rule_enc_type,
                hidden       = rule_enc_hidden,
            )
        self._pre_block_cache = None

        self.yinyang_attn = nn.ModuleList([
            CPYinyangCrossAttention(
                d_model      = self.base.hidden_size,
                rule_d_model = rule_width,
                embed_dim    = adapter_rank,
                n_heads      = 8,
                strict_causal= strict_causal,
                gate_init    = gate_init,
            )
            for _ in range(n_adapters)
        ])

        if encoder_injected:
            # Learned pitch-class encoder replaces the hard one-hot W_E lookup.
            # Encoder outputs N_ROOTS=12 dims only (dims 0-11); _encoder_injected_rule_hidden
            # zero-pads to d_model before adding frozen W_pos.
            if encoder_type == 'token_mlp':
                self.rule_input_encoder = BassTokMlpEncoder()
            else:
                self.rule_input_encoder = BassRuleInputEncoder()

        if bidirectional:
            # Learned AR→rule projection (one per adapter layer).
            # Replaces the TracR rule model: AR hidden states are projected to
            # TRACR_D_MODEL space and used as rule_hidden, so the adapter learns
            # to extract the rule signal from the base model's representations
            # rather than reading pc[:, 0] from the input sequence.
            self.ar_to_rule = nn.ModuleList([
                nn.Linear(self.base.hidden_size, TRACR_D_MODEL)
                for _ in range(n_adapters)
            ])

    # ------------------------------------------------------------------
    # Training forward  (full sequence, layer-by-layer injection)
    # ------------------------------------------------------------------

    def _cur_pc(self, x_proc: torch.Tensor) -> torch.Tensor:
        """Extract current pitch class at each position from preprocessed tokens."""
        B, T = x_proc.shape[0], x_proc.shape[1]
        key     = (x_proc[:, 0, 1] % 128 % 12).clamp(0, 11)   # (B,)
        t_idx   = torch.arange(T, device=x_proc.device)
        offsets = self.rule_model._offsets[t_idx % 4]           # (T,)
        return (key[:, None] + offsets[None, :]) % 12           # (B, T)

    def _encoder_injected_rule_hidden(self, x_proc: torch.Tensor) -> torch.Tensor:
        """Encoder-injected rule_hidden: learned embedding for each pitch class.

        Reads key = pc[:, 0], computes cur_pc[t] = (key + OFFSETS[t%4]) % 12,
        then returns encoder(cur_pc) + W_pos[t%4].  Mirrors the analytical rule
        model but with a learned dense embedding instead of one-hot.
        """
        t_idx   = torch.arange(x_proc.shape[1], device=x_proc.device)
        cur_pc  = self._cur_pc(x_proc)                          # (B, T)
        enc     = self.rule_input_encoder(cur_pc)               # (B, T, N_ROOTS=12)
        d       = self.rule_model.d_model
        h       = F.pad(enc, (0, d - enc.shape[-1]))            # (B, T, d_model)
        pos_emb = self.rule_model.W_pos[t_idx % 4]             # (T, d_model)
        return h + pos_emb.unsqueeze(0)

    def _ar_state_encoder_logits(self, x_proc: torch.Tensor):
        """(pre-softmax logits, target) for the ar_state encoder.

        The target is the PREVIOUS beat's pitch class, because the pre-block
        state at index t encodes beat t-1. Index 0 is excluded by pointing it
        at itself, which costs one position out of T.
        """
        h_pre = self._pre_block_cache
        if h_pre is None:
            raise RuntimeError('call forward() before get_encoder_logits()')
        pc = x_proc[:, :, 1] % 128 % 12
        tgt = torch.zeros_like(pc)
        tgt[:, 1:] = pc[:, :-1]
        tgt[:, 0]  = pc[:, 0]
        return self.rule_input_encoder.logits(h_pre), tgt

    def get_encoder_logits(self, x_proc: torch.Tensor):
        """Dims 0-11 of the raw encoder output as current-pitch-class logits.

        Returns (enc_logits, cur_pc) where:
          enc_logits : (B, T, 12)  — softmax should peak at cur_pc[b, t]
          cur_pc     : (B, T)      — ground-truth current pitch class
        Returns None if encoder_injected is False.
        """
        if self.rule_input == 'ar_state':
            return self._ar_state_encoder_logits(x_proc)
        if not self.encoder_injected:
            return None
        cur_pc  = self._cur_pc(x_proc)                           # (B, T)
        enc_out = self.rule_input_encoder(cur_pc)                # (B, T, N_ROOTS=12)
        return enc_out, cur_pc                                   # (B,T,12), (B,T)

    def _bar_key_index(self, T: int, device) -> torch.Tensor:
        """Beat index of each bar's key, for rule_rate='bar'.

        rule_hidden[t] holds the root of bar t//spc, so bar b is readable from
        t = spc*b onward -- except bar 0, whose row at t=0 is deliberately
        zeroed (nothing is knowable before the first beat). Its first informative
        row is t=1. A plain stride-spc subsample would keep that zero row and
        drop 1,2,3, which would delete bar 0's root for EVERY query rather than
        just the one at t=0.
        """
        spc = int(self.rule_subbeats_per_chord)
        idx = [min(1, T - 1) if b == 0 else b * spc
               for b in range((T + spc - 1) // spc)]
        return torch.tensor([i for i in idx if i < T], device=device)

    def _rule_keys(self, rule_hidden: torch.Tensor):
        """(keys, key_positions) for the configured rule rate."""
        if rule_hidden is None or not bool(self.rule_rate_bar):
            return rule_hidden, None
        idx = self._bar_key_index(rule_hidden.shape[1], rule_hidden.device)
        return rule_hidden.index_select(1, idx), idx

    def _tonic_chord(self, x_proc: torch.Tensor) -> torch.Tensor:
        """(B,) tonic chord index 0..23, read from the prompt's first bar.

        v6's rule is keyed on a CHORD, so the prompt has to disclose both
        halves of it, and they live in different places:

          root     slot 0 of step 0 -- the bass note on the downbeat, which is
                   where prepare_v6_data put it and what its invariant checks
          quality  the duration-weighted mass on the major third against the
                   minor third over the rest of bar 0, excluding slot 0 so a
                   bass passing through the third cannot decide it

        The same definition census_v6_quality and prepare_v6_data use on the
        data, so the chord the adapter reads is the chord the dataset was
        selected for. The data prep guarantees bar 0 states it unambiguously
        (its 'tonic CHORD readable from bar 0' invariant), so ties cannot
        arise on data built by it; a tie here resolves to major.
        """
        spc = max(1, int(self.rule_subbeats_per_chord))
        bar = x_proc[:, :min(spc, x_proc.shape[1]), :]            # (B, n, subseq)
        B, n, W2 = bar.shape
        pairs = bar.view(B, n, W2 // 2, 2)
        root = (pairs[:, 0, 0, 1] % 128 % 12).clamp(0, 11)        # (B,)
        valid = (pairs[..., 0] < 127) & (pairs[..., 1] >= 128)
        valid[:, :, 0] = False                                    # drop the bass
        dur_idx = (pairs[..., 1] // 128 - 1).clamp(0, len(DURATION_TEMPLATES) - 1)
        dur = torch.as_tensor(DURATION_TEMPLATES, device=x_proc.device,
                              dtype=torch.float32)[dur_idx]
        t = torch.arange(n, device=x_proc.device).view(1, n, 1)
        w = (torch.minimum(dur, (n - t).float()).clamp(min=0) * valid)
        rel = ((pairs[..., 1] % 128) - root.view(B, 1, 1)) % 12
        maj = (w * (rel == 4)).sum((1, 2))
        mino = (w * (rel == 3)).sum((1, 2))
        return root + 12 * (mino > maj).long()

    def _bar_minor(self, x_proc: torch.Tensor) -> torch.Tensor:
        """(B, n_bars) bool: is each bar's chord minor, read as _tonic_chord
        reads bar 0 -- duration-weighted minor third against major third
        above the bar's downbeat bass, slot 0 excluded."""
        spc = max(1, int(self.rule_subbeats_per_chord))
        B, T, W2 = x_proc.shape
        n_bars = (T + spc - 1) // spc
        out = torch.zeros(B, n_bars, dtype=torch.bool, device=x_proc.device)
        for b in range(n_bars):
            bar = x_proc[:, b * spc:min((b + 1) * spc, T), :]
            n = bar.shape[1]
            pairs = bar.reshape(B, n, W2 // 2, 2)
            root = (pairs[:, 0, 0, 1] % 128 % 12).clamp(0, 11)
            valid = (pairs[..., 0] < 127) & (pairs[..., 1] >= 128)
            valid[:, :, 0] = False
            dur_idx = (pairs[..., 1] // 128 - 1).clamp(0, len(DURATION_TEMPLATES) - 1)
            dur = torch.as_tensor(DURATION_TEMPLATES, device=x_proc.device,
                                  dtype=torch.float32)[dur_idx]
            t = torch.arange(n, device=x_proc.device).view(1, n, 1)
            w = torch.minimum(dur, (n - t).float()).clamp(min=0) * valid
            rel = ((pairs[..., 1] % 128) - root.view(B, 1, 1)) % 12
            out[:, b] = (w * (rel == 3)).sum((1, 2)) > (w * (rel == 4)).sum((1, 2))
        return out

    def _observed_chords(self, x_proc: torch.Tensor) -> torch.Tensor:
        """(B, T) chord index 0..23 at every position: v5's token (the bass
        pitch class in slot 0 at t) with the quality of t's bar. At t = 0 this
        is exactly _tonic_chord."""
        spc = max(1, int(self.rule_subbeats_per_chord))
        pc = (x_proc[:, :, 1] % 128 % 12).clamp(0, 11)
        bar = torch.arange(x_proc.shape[1], device=x_proc.device) // spc
        return pc + 12 * self._bar_minor(x_proc)[:, bar].long()

    def _rule_hidden(self, x_proc: torch.Tensor) -> torch.Tensor:
        """Extract pitch classes from preprocessed tokens and run frozen TracR rule model.

        x_proc : (B, T, subseq_len)  preprocessed CP tokens
          slot 1 = pitch + (dur+1)*128  →  pitch = slot1 % 128  →  pc = pitch % 12
        Rule model reads key = pc[:, 0] and returns hidden (B, T, 16) where
        hidden[t] encodes the CURRENT pitch class: (key + OFFSETS[t%4]) % 12.
        """
        if self.rule_mode in ('chord_compiled', 'ruleset_compiled'):
            # v5's path over chords: the compiled program reads the OBSERVED
            # stream, shifted right by one so index t carries beat t-1, and
            # row 0 is zeroed. The token at t is the bass pitch class at t
            # (v5's token) plus the quality of t's bar.
            tok = self._observed_chords(x_proc)
            tok_shift = torch.zeros_like(tok)
            tok_shift[:, 1:] = tok[:, :-1]
            rh = self.rule_model.rule_hidden(tok_shift).clone()
            rh[:, 0] = 0.0
            return rh
        if self.rule_mode.startswith('chord'):
            # Straight from the rule model's own analytic construction -- the
            # adapter supplies the tonic chord and reads the residual stream
            # back, and holds no second copy of the rule.
            return self.rule_model.build_rule_hidden_analytic(
                self._tonic_chord(x_proc), x_proc.shape[1], x_proc.device)
        pc = x_proc[:, :, 1] % 128 % 12   # (B, T)
        if self.rule_mode == 'compiled':
            # Shift right by one so stream index t carries beat t-1, matching
            # what the host has at that position. Without this the rule model
            # reads beat t while the adapter at t is predicting beat t --
            # measured: corrupting beat 8 moved rule_hidden[8] by 0.333.
            pc_shift = torch.zeros_like(pc)
            pc_shift[:, 1:] = pc[:, :-1]
            rh = self.rule_model.rule_hidden(pc_shift).clone()
            rh[:, 0] = 0.0          # nothing is known before the first beat
            return rh
        _, h = self.rule_model(pc, return_hidden=True)   # (B, T, 16)
        return h

    def _ruleset_hidden_so_far(self, x_proc: torch.Tensor, T: int) -> torch.Tensor:
        """(B, T, rule_d_model) for ruleset_compiled from the first n steps.

        The steps are padded to T with pad tokens -- not valid notes, so they
        change neither a bar's root nor its quality -- and run through the
        same _rule_hidden the training forward uses. Row t depends only on
        beats < t, so rows <= n are exact."""
        B, n, W = x_proc.shape
        if n < T:
            pad = x_proc.new_full((B, T - n, W), self.base.tokenizer.pad_token)
            x_proc = torch.cat([x_proc, pad], dim=1)
        return self._rule_hidden(x_proc[:, :T])

    def _ar_state_rule_hidden(self, h_pre: torch.Tensor) -> torch.Tensor:
        """rule_hidden with no external input to the rule model.

        h_pre : (B, T, hidden_size) -- cat([sos, local_encode(x)[:-1]]), the
        representation entering the global blocks. Index t encodes beat t-1,
        which is exactly the shifted view the rule model expects at
        input_shift=-1, so no further realignment is needed.
        """
        rm   = self.rule_model
        T    = h_pre.shape[1]
        dev  = h_pre.device
        p    = self.rule_input_encoder(h_pre)                      # (B, T, 12)
        h    = F.pad(p, (0, rm.d_model - p.shape[-1]))
        h    = (h + rm.W_phase[rm.phase_at(T, dev, rm.input_shift)].unsqueeze(0)
                  + rm.W_phase_next[
                        rm.phase_at(T, dev, rm.input_shift + rm.shift)].unsqueeze(0)
                  + rm.first_marker(T, dev).unsqueeze(0))
        h    = rm.mlp(rm.attention(h))
        rh   = h.index_select(-1, rm._view_dims).clone()
        rh[:, 0] = 0.0          # nothing is knowable before the first beat
        return rh

    def train(self, mode: bool = True):
        """Optionally hold the frozen host in eval mode while training.

        Lightning calls train() on the whole module, which switches the frozen
        base back on and leaves its hidden/attention dropout (0.1 each) active.
        That dropout cannot regularise weights which are not learning; what it
        does is force the adapter to tolerate noisy host states. Whether that
        helps is an empirical question, so it is a flag rather than a fix.
        """
        super().train(mode)
        if mode and self.freeze_base_eval:
            self.base.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, seq_len, subseq_len)  preprocessed CP tokens
        Returns logits of shape (B, seq_len, subseq_len, vocab_size) via local_decode.
        """
        base = self.base
        batch_size, seq_len, _ = x.shape

        # local_encode applies dropout, so it must run ONCE: calling it again
        # for the encoder would hand it a different mask than the adapter sees.
        h, emb = base.local_encode(x)
        h = h.view(batch_size, seq_len, base.hidden_size)
        sos = base.global_sos.view(1, 1, -1).expand(batch_size, 1, -1)
        h = torch.cat([sos, h[:, :-1]], dim=1)   # (B, seq_len, hidden)
        self._pre_block_cache = h                # reused by get_encoder_logits

        if self.rule_input == 'ar_state':
            rule_hidden = self._ar_state_rule_hidden(h)
        elif self.encoder_injected:
            rule_hidden = self._encoder_injected_rule_hidden(x)
        elif self.bidirectional:
            rule_hidden = None
        else:
            rule_hidden = self._rule_hidden(x)

        rule_hidden, rule_key_pos = self._rule_keys(rule_hidden)

        mask = base.buffered_future_mask(h)

        # RoFormer applies rotary embeddings ONLY when sinusoidal_pos is passed
        # (RoFormerSelfAttention: `if not is_cross_attention and sinusoidal_pos
        # is not None`). cp_transformer runs the global stack as
        # self.model(h, ...), so RoFormerEncoder.forward computes this and hands
        # it to every layer -- which is how the host was pretrained, and what
        # global_sampling already does. Iterating base.model.layer by hand
        # without it silently disables rotary, so the adapter was trained
        # against a host running a different function from the one it is
        # deployed on. Verified: the manual loop without this differs from
        # RoFormerEncoder by 0.416 max-abs; with it, by 0.0.
        sinusoidal_pos = base.model.embed_positions(h.shape[:-1], 0)[None, None, :, :]

        for i, layer in enumerate(base.model.layer):
            h = layer(h, attention_mask=mask, sinusoidal_pos=sinusoidal_pos)[0]
            if (i + 1) % self.n_skip == 0:
                adapter_idx = (i + 1) // self.n_skip - 1
                rule_h = self.ar_to_rule[adapter_idx](h) if self.bidirectional else rule_hidden
                h = h + self.yinyang_attn[adapter_idx](
                    h, rule_h, sub_offset=0, key_positions=rule_key_pos)

        return base.local_decode(h, emb)

    def loss(self, x: torch.Tensor, pitch_shift: torch.Tensor) -> torch.Tensor:
        x_proc = self.base.preprocess(x, pitch_shift)
        logits = self(x_proc)
        return F.cross_entropy(
            logits.view(-1, self.base.tokenizer.n_tokens),
            x_proc.view(-1),
            ignore_index=self.base.tokenizer.pad_token,
        )

    # ------------------------------------------------------------------
    # Autoregressive sampling  (KV cache for global transformer,
    # adapter applied incrementally at the last position only)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def global_sampling(
        self,
        x:           torch.Tensor,   # (B, seed_len, subseq_len)  seed subbeats (preprocessed)
        max_seq_len: int   = 384,
        temperature: float = 1.0,
        sampling_func = None,
        correct_all_positions: bool = True,
    ) -> list:
        base = self.base
        batch_size, seed_len, subseq_len = x.shape

        # Pre-compute rule_hidden for standard and encoder_injected modes.
        # Bidirectional computes rule_hidden on-the-fly from AR states each step.
        pc_0 = (x[:, 0, 1] % 128 % 12).clamp(0, 11)   # (B,) starting pitch class
        if self.encoder_injected:
            t_idx   = torch.arange(max_seq_len, device=x.device)
            offsets = self.rule_model._offsets[t_idx % 4]               # (max_seq_len,)
            cur_pc  = (pc_0[:, None] + offsets[None, :]) % 12           # (B, max_seq_len)
            d       = self.rule_model.d_model
            h_enc   = self.rule_input_encoder(cur_pc)                    # (B, max_seq_len, 12)
            h_enc   = F.pad(h_enc, (0, d - h_enc.shape[-1]))            # (B, max_seq_len, d)
            pos_emb = self.rule_model.W_pos[t_idx % 4]                  # (max_seq_len, d)
            rule_hidden = h_enc + pos_emb.unsqueeze(0)
        elif self.rule_mode == 'ruleset_compiled':
            # Depends on what has been generated, so it is rebuilt each step
            # below from the stream so far (_ruleset_hidden_so_far).
            rule_hidden = self._ruleset_hidden_so_far(x, max_seq_len)
        elif self.rule_mode.startswith('chord'):
            tonic = self._tonic_chord(x)
            rule_hidden = self.rule_model.build_rule_hidden_analytic(
                tonic, max_seq_len, x.device)
        elif not self.bidirectional:
            rule_hidden = self.rule_model.build_rule_hidden_analytic(pc_0, max_seq_len, x.device)
        else:
            rule_hidden = None

        rule_hidden, rule_key_pos = self._rule_keys(rule_hidden)

        # Encode seed subbeats
        h_seed, _ = base.local_encode(x)
        h_seed = h_seed.view(batch_size, seed_len, base.hidden_size)
        sos = base.global_sos.view(1, 1, -1).expand(batch_size, 1, -1)
        h = torch.cat([sos, h_seed], dim=1)  # (B, seed_len+1, hidden)

        y = [x[:, i, :] for i in range(seed_len)]

        for i in range(seed_len, max_seq_len):

            if self.rule_mode == 'ruleset_compiled' and i > seed_len:
                # The rule set reads the bars played so far, generated ones
                # included, exactly as the training forward reads the data:
                # row t sees beats < t, so rows <= i are final once beats
                # 0..i-1 exist, and rows > i are masked by the adapter's
                # causal mask anyway.
                rule_hidden, rule_key_pos = self._rule_keys(
                    self._ruleset_hidden_so_far(torch.stack(y, dim=1), max_seq_len))

            # RoFormerEncoder does not accumulate KV cache in this transformers version;
            # run full sequence with causal mask each step (O(n^2) but correct).
            attn_mask = base.buffered_future_mask(h)
            sinusoidal_pos = base.model.embed_positions(h.shape[:-1], 0)[None, None, :, :]

            h_out = h
            for j, layer in enumerate(base.model.layer):
                h_out = layer(h_out, attention_mask=attn_mask, sinusoidal_pos=sinusoidal_pos)[0]

                # Inject adapter after every n_skip layers, modifying last position only
                if (j + 1) % self.n_skip == 0:
                    adapter_idx = (j + 1) // self.n_skip - 1
                    # Bidirectional: project the full AR sequence to rule space on-the-fly;
                    # the cross-attention query (last position) can then attend to the full
                    # AR-derived rule trajectory up to step i.
                    rule_h = self.ar_to_rule[adapter_idx](h_out) if self.bidirectional else rule_hidden
                    if correct_all_positions:
                        # Exactly the training forward (see forward()): every
                        # position is corrected, with absolute beat 0 at index
                        # 0, so the host's self-attention at the last position
                        # reads CORRECTED earlier beats, as it did in training.
                        h_out = h_out + self.yinyang_attn[adapter_idx](
                            h_out, rule_h, sub_offset=0,
                            key_positions=rule_key_pos)
                    else:
                        # Legacy path, kept only to reproduce numbers measured
                        # before the mismatch was found. Correcting the last
                        # position alone leaves every earlier position at its
                        # uncorrected base representation -- the full global
                        # stack is recomputed from `h` each step, and `h`
                        # accumulates only local-encoded beats, so an earlier
                        # correction is neither persisted nor recomputed. On
                        # cp_yy_frozen this cost 0.500 accuracy on unseen keys
                        # (0.348 vs 0.848) and 0.228 overall.
                        correction = self.yinyang_attn[adapter_idx](
                            h_out[:, -1:, :], rule_h, sub_offset=i,
                            key_positions=rule_key_pos
                        )
                        h_out = torch.cat([h_out[:, :-1, :], h_out[:, -1:, :] + correction], dim=1)

            # Sample next subbeat from last global hidden state
            # subseq_len, not the default 32: see cp_transformer.global_sampling.
            y_next = base.local_sampling(
                h_out[:, -1], max_subseq_len=subseq_len, temperature=temperature,
                global_step=i, sampling_func=sampling_func,
            )
            y.append(y_next)

            # Encode next subbeat and append to h for next step
            h_enc = base.local_encode(y_next.unsqueeze(1))[0].unsqueeze(1)
            h = torch.cat([h, h_enc], dim=1)

        return y
