"""
X11 step 1: activation patching. Does the MIDI model USE the key and the
position in the cadence cycle when it picks the next chord?

The cadence rule says next chord = CADENCE[tonic][phase]. For each pair of
inputs that differ in one of those two variables, run the BASE input, but at
layer l, at the step just before the next downbeat, replace the hidden state
with the SOURCE input's. If the model's prediction moves to the chord the
rule gives for the swapped variable, layer l at that position carries that
variable in a form the model uses.

Readout. The global position just before bar c's downbeat has seen the c
context bars and predicts the downbeat step. The model's prediction is the
chord, of 24, whose version of the base's real downbeat step it finds most
likely (teacher-forced NLL of all the step's tokens). The 24 versions are
cadence_preference.candidate_bar re-harmonisations: root transposed, third
moved for the other quality. The downbeat step depends only on the context, so
one global pass per (pair, layer) serves all 24 candidates through the local
decoder.

Whole-bar readout (--readout bar, or both, the default). The downbeat step
alone can be thin (a bass root, or only drums), which makes major/minor or
all 24 versions identical. So the 24 versions of the WHOLE real next bar are
also scored: the global sequence is context + candidate bar, teacher-forced,
and the NLL is summed over its 16 steps (pad ignored, as in training). The
patch stays at the pre-downbeat position; later steps read it via attention.
Diagnostics per pair: pitch classes on the downbeat and in the bar, and
whether the unpatched best two candidates tie.

Our functional-alignment models (--model NAME=fa:<run>, see FANet) run the
same pairs. Their rule model gets each window's tonic and bar position; the
base model inside them sees the same window as every other model. They add
one test, the rule swap: A's input with B's rule-model input (rule_cf), which
asks whether the choice follows the rule model. pairs.csv records each
window's start bar (base_off, src_off): training windows always start on a
cycle start, so base_off % 4 shows whether that alignment matters.

Pair types (base and source always have the same number of context bars):

  key            source = base transposed by d semitones (1..6 either way),
                 drums untouched. Same phase. Rule's answer under the swap:
                 CADENCE[source tonic][base phase].
  phase          source = the same span started 1-3 bars later. Same key.
                 Answer: CADENCE[tonic][source phase]. Pairs where that equals
                 the base answer (I after I) are skipped: nothing would move.
  phase_after_I  the clean phase test. Base and source both END on a I bar:
                 base on the cycle's last I (next: I), source on its first
                 (next: IV), or the reverse. The previous chord is identical,
                 so only a representation of position in the cycle can move
                 the prediction.

Models: hosts only (no adapter) -- base, finetune, random init.

Metrics per (model, pair type, layer), for trained and held-out tonics:
  base_acc   unpatched base predicts its rule chord (the model's own knowledge);
             a k-way tie for best that includes it counts 1/k
  src_acc    unpatched source predicts its rule chord
  iia        patched base predicts the counterfactual chord
  iia_cond   the same, over pairs where base_acc and src_acc both hold
  dlogp      mean change in log p(counterfactual) under the 24-way softmax
  full_cf    base's candidates scored after the whole SOURCE context: picks the
             counterfactual chord (the ceiling for a one-position patch)
  full_stay  ... still picks the base's rule chord, i.e. the unedited real
             bar wins without the context that licenses it (real-bar bias)
  base_root_acc  unpatched pick has the rule chord's root (quality ignored)

    python -m midi_adapter.cadence_patching \\
        --data_prefix $WORK/data/v6_chordal --out_dir $WORK/patch_r1 \\
        --model base=$BASE_CKPT \\
        --model finetune=$WORK/checkpoints_v6/cp_bass_ft_v6_s1 \\
        --model random=random:0
"""

from __future__ import annotations

import argparse
import collections
import csv
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cp_transformer import RoFormerSymbolicTransformer
from midi_adapter.cadence_preference import candidate_bar, HOLD_OUT
from models.chord_tracr_rule_model import (
    ChordTracrRuleModel, CHORD_NAMES, N_CHORDS, chord_index, chord_root,
    chord_is_minor,
)

BAR = 16
CYCLE = 4


# ---------------------------------------------------------------------------
# Pairs
# ---------------------------------------------------------------------------

def transpose_window(win: torch.Tensor, d: int) -> torch.Tensor:
    out = win.clone().long().view(win.shape[0], -1, 4)
    prog, pitch = out[..., 0], out[..., 1]
    pitched = (pitch != 255) & (prog != 254) & (prog != 127)
    p = torch.where(pitched, pitch + d, pitch)
    p = torch.where(pitched & (p > 127), p - 12, p)
    p = torch.where(pitched & (p < 0), p + 12, p)
    out[..., 1] = p
    return out.view(win.shape[0], -1).to(win.dtype)


def make_pairs(prefix, rule, ctx_bars, per_span, max_spans, seed):
    """[dict(type, base, src, base_rule, src_rule, cf, base_cand, src_cand,
    tonic, heldout, ...)]; base/src are raw context windows (ctx_bars*16 steps),
    *_cand the raw real next bar of each, which the 24 candidates re-voice."""
    held = {CHORD_NAMES.index(n) for n in HOLD_OUT}
    rng = np.random.default_rng(seed)
    L = ctx_bars * BAR
    pairs = []
    for split in ('finetune', 'unseen'):
        path = f'{prefix}_{split}.pt'
        if not os.path.exists(path):
            continue
        data = torch.load(path, weights_only=True)
        length = torch.load(f'{prefix}_{split}.length.pt', weights_only=True)
        chords = torch.load(f'{prefix}_{split}.chords.pt', weights_only=True)
        start = (torch.cumsum(length, 0) - length).tolist()
        idx = [i for i in range(len(length)) if split == 'unseen' or i % 10 < 2]
        if max_spans and len(idx) > max_spans:
            idx = sorted(rng.choice(idx, max_spans, replace=False).tolist())
        n0 = len(pairs)
        for i in idx:
            tonic = int(chords[i])
            n_bars = int(length[i]) // BAR
            span = data[start[i]:start[i] + n_bars * BAR]
            cad = lambda t, ph: int(rule.cadence[t, ph % CYCLE])

            def window(s):          # context bars s..s+c-1, next bar s+c
                return span[s * BAR:s * BAR + L], span[s * BAR + L:s * BAR + L + BAR]

            max_s = n_bars - ctx_bars - 1          # last start with a next bar
            if max_s < 0:
                continue
            common = dict(tonic=tonic, heldout=int(tonic in held), split=split, span=i)
            starts = rng.permutation(np.arange(max_s + 1))[:per_span]
            for s in starts:
                s = int(s)
                b_ctx, b_next = window(s)
                b_ph = (s + ctx_bars) % CYCLE
                # key: transpose the whole input (context and next bar)
                d = int(rng.choice([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6]))
                st = chord_index((chord_root(tonic) + d) % 12, chord_is_minor(tonic))
                pairs.append(dict(type='key', base=b_ctx, src=transpose_window(b_ctx, d),
                                  base_cand=b_next, src_cand=transpose_window(b_next, d),
                                  base_rule=cad(tonic, b_ph), src_rule=cad(st, b_ph),
                                  cf=cad(st, b_ph), shift=d, base_off=s, src_off=s,
                                  src_tonic=st, **common))
                # phase: same span, later start
                later = [t for t in range(s + 1, min(s + 4, max_s + 1))]
                if later:
                    t = int(rng.choice(later))
                    s_ctx, s_next = window(t)
                    s_ph = (t + ctx_bars) % CYCLE
                    if cad(tonic, s_ph) != cad(tonic, b_ph):
                        pairs.append(dict(type='phase', base=b_ctx, src=s_ctx,
                                          base_cand=b_next, src_cand=s_next,
                                          base_rule=cad(tonic, b_ph),
                                          src_rule=cad(tonic, s_ph),
                                          cf=cad(tonic, s_ph), shift=t - s, base_off=s,
                                          src_off=t, src_tonic=tonic, **common))
            # phase_after_I: contexts ending on the cycle's last I (next phase
            # 0) and on its first I (next phase 1). Every such pair, both ways.
            ends0 = [s for s in range(max_s + 1) if (s + ctx_bars) % CYCLE == 0]
            ends1 = [s for s in range(max_s + 1) if (s + ctx_bars) % CYCLE == 1]
            for a, b in [(x, y) for x in ends0 for y in ends1][:per_span]:
                for bs, ss in ((a, b), (b, a)):
                    b_ctx, b_next = window(bs)
                    s_ctx, s_next = window(ss)
                    b_ph, s_ph = (bs + ctx_bars) % CYCLE, (ss + ctx_bars) % CYCLE
                    pairs.append(dict(type='phase_after_I', base=b_ctx, src=s_ctx,
                                      base_cand=b_next, src_cand=s_next,
                                      base_rule=cad(tonic, b_ph),
                                      src_rule=cad(tonic, s_ph),
                                      cf=cad(tonic, s_ph), shift=ss - bs, base_off=bs,
                                      src_off=ss, src_tonic=tonic, **common))
        c = collections.Counter(p['type'] for p in pairs[n0:])
        print(f'  {split}: {len(idx)} spans -> ' + ', '.join(f'{k} {v}' for k, v in sorted(c.items())))
    return pairs


def make_pairs_foreign(prefix, rule, ctx_bars, per_span, max_spans, seed):
    """Copy-free pairs (--foreign). Same three types, but

      * phase / phase_after_I: the source context comes from a DIFFERENT
        piece in the same tonic, so the base's next bar is never in it;
      * candidates: the 24 versions re-voice a bar from yet another piece of
        that tonic, whose chord is neither the base's rule chord nor the
        counterfactual. Every candidate the metrics care about is then an
        edit of a bar that does not continue either context, so only the
        context's harmony can make one win.

    base_cand_chord / src_cand_chord record the foreign bar's own chord."""
    held = {CHORD_NAMES.index(n) for n in HOLD_OUT}
    rng = np.random.default_rng(seed)
    L = ctx_bars * BAR
    pairs = []
    for split in ('finetune', 'unseen'):
        path = f'{prefix}_{split}.pt'
        if not os.path.exists(path):
            continue
        data = torch.load(path, weights_only=True)
        length = torch.load(f'{prefix}_{split}.length.pt', weights_only=True)
        chords = torch.load(f'{prefix}_{split}.chords.pt', weights_only=True)
        start = (torch.cumsum(length, 0) - length).tolist()
        idx = [i for i in range(len(length)) if split == 'unseen' or i % 10 < 2]
        if max_spans and len(idx) > max_spans:
            idx = sorted(rng.choice(idx, max_spans, replace=False).tolist())
        nb = {i: int(length[i]) // BAR for i in idx}
        by_tonic = collections.defaultdict(list)
        for i in idx:
            if nb[i] >= ctx_bars + 1:
                by_tonic[int(chords[i])].append(i)
        cad = lambda t, ph: int(rule.cadence[t, ph % CYCLE])

        def bar(i, k):
            return data[start[i] + k * BAR:start[i] + (k + 1) * BAR]

        def window(i, s):
            return data[start[i] + s * BAR:start[i] + s * BAR + L]

        def foreign(tonic, exclude, avoid):
            pool = [j for j in by_tonic[tonic] if j not in exclude]
            for _ in range(20):
                if not pool:
                    return None
                j = int(rng.choice(pool))
                ks = [k for k in range(nb[j]) if cad(tonic, k) not in avoid]
                if ks:
                    k = int(rng.choice(ks))
                    return bar(j, k), cad(tonic, k), j
            return None

        n0 = len(pairs)
        for i in idx:
            tonic = int(chords[i])
            max_s = nb[i] - ctx_bars - 1
            others = [j for j in by_tonic[tonic] if j != i]
            if max_s < 0 or not others:
                continue
            common = dict(tonic=tonic, heldout=int(tonic in held), split=split, span=i)
            for s in rng.permutation(np.arange(max_s + 1))[:per_span]:
                s = int(s)
                b_ctx, b_ph = window(i, s), (s + ctx_bars) % CYCLE
                b_rule = cad(tonic, b_ph)
                # key: source = base transposed; candidates from a foreign bar
                d = int(rng.choice([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6]))
                st = chord_index((chord_root(tonic) + d) % 12, chord_is_minor(tonic))
                f = foreign(tonic, {i}, {b_rule})
                if f is not None:
                    fb, fx, _ = f
                    fx_t = chord_index((chord_root(fx) + d) % 12, chord_is_minor(fx))
                    pairs.append(dict(type='key', base=b_ctx, src=transpose_window(b_ctx, d),
                                      base_cand=fb, src_cand=transpose_window(fb, d),
                                      base_cand_chord=fx, src_cand_chord=fx_t,
                                      base_rule=b_rule, src_rule=cad(st, b_ph),
                                      cf=cad(st, b_ph), shift=d, base_off=s, src_off=s,
                                      src_tonic=st, **common))
                # phase: source from another piece, other next chord
                j = int(rng.choice(others))
                ts = [t for t in range(nb[j] - ctx_bars)
                      if cad(tonic, t + ctx_bars) != b_rule]
                if ts:
                    t = int(rng.choice(ts))
                    cf = cad(tonic, t + ctx_bars)
                    f = foreign(tonic, {i, j}, {b_rule, cf})
                    if f is not None:
                        fb, fx, _ = f
                        pairs.append(dict(type='phase', base=b_ctx, src=window(j, t),
                                          base_cand=fb, src_cand=fb,
                                          base_cand_chord=fx, src_cand_chord=fx,
                                          base_rule=b_rule, src_rule=cf, cf=cf,
                                          shift=-1, base_off=s, src_off=t,
                                          src_tonic=tonic, **common))
            # phase_after_I: base ends on the cycle's last I (next I) or its
            # first I (next IV); source from another piece, the other case.
            for _ in range(per_span):
                j = int(rng.choice(others))
                for e_b, e_s in ((0, 1), (1, 0)):
                    sb = [x for x in range(max_s + 1) if (x + ctx_bars) % CYCLE == e_b]
                    ss = [x for x in range(nb[j] - ctx_bars) if (x + ctx_bars) % CYCLE == e_s]
                    if not sb or not ss:
                        continue
                    xb, xs = int(rng.choice(sb)), int(rng.choice(ss))
                    br, cf = cad(tonic, xb + ctx_bars), cad(tonic, xs + ctx_bars)
                    f = foreign(tonic, {i, j}, {br, cf})
                    if f is None:
                        continue
                    fb, fx, _ = f
                    pairs.append(dict(type='phase_after_I', base=window(i, xb), src=window(j, xs),
                                      base_cand=fb, src_cand=fb,
                                      base_cand_chord=fx, src_cand_chord=fx,
                                      base_rule=br, src_rule=cf, cf=cf, shift=-1,
                                      base_off=xb, src_off=xs, src_tonic=tonic, **common))
        c = collections.Counter(p['type'] for p in pairs[n0:])
        print(f'  {split} (foreign): {len(idx)} spans -> '
              + ', '.join(f'{k} {v}' for k, v in sorted(c.items())))
    return pairs


# ---------------------------------------------------------------------------
# Model pieces
# ---------------------------------------------------------------------------

class FANet(torch.nn.Module):
    """Our functional-alignment model (base model + adapters + rule model)
    behind the base model's interface, so every probe runs on it unchanged.

    The rule model's input. In use the model sees a song from its first bar:
    the rule model reads the tonic chord there and the cycle phase from the
    position. A probe window starts at bar `off` of its piece, so the rule
    model is run over the piece from bar 0 for the piece's tonic and its
    rows for the window are taken, which is what it would hold had the
    window been reached from the start. The BASE MODEL still sees only the
    window, the same input every other model gets. rule = (tonic (B,),
    window start bar (B,)).

    Hidden state of layer l = the residual stream after block l AND its
    adapter (n_skip=1 puts one after every block), so a patch replaces what
    the next block reads. The rule model's rows are not patched: a swap at
    layer l changes the stream, and every adapter above still reads A's rule.
    """

    def __init__(self, yy):
        super().__init__()
        self.yy = yy

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.yy.base, name)

    @property
    def num_layers(self):
        return len(self.yy.base.model.layer)

    def rule_rows(self, rule, T):
        tonic, off = rule
        yy = self.yy
        off = off.long() * int(yy.rule_subbeats_per_chord)
        Tm = int(off.max()) + T
        rh = yy.rule_model.build_rule_hidden_analytic(tonic.long(), Tm, tonic.device)
        idx = off[:, None] + torch.arange(T, device=rh.device)[None]
        rh = rh.gather(1, idx[..., None].expand(-1, -1, rh.shape[-1]))
        return yy._rule_keys(rh)

    def run_global(self, h, patch=None, rule=None):
        yy, base = self.yy, self.yy.base
        rh, kp = self.rule_rows(rule, h.shape[1])
        layer_p = patch[0] if patch is not None else -1
        if layer_p == 0:
            h = h.clone()
            h[:, patch[1]] = patch[2]
        mask = base.buffered_future_mask(h)
        sinusoidal_pos = base.model.embed_positions(h.shape[:-1], 0)[None, None, :, :]
        hs = [h]
        for i, layer in enumerate(base.model.layer):
            h = layer(h, attention_mask=mask, sinusoidal_pos=sinusoidal_pos)[0]
            if (i + 1) % yy.n_skip == 0:
                a = (i + 1) // yy.n_skip - 1
                h = h + yy.yinyang_attn[a](h, rh, sub_offset=0, key_positions=kp)
            if layer_p == i + 1:
                h = h.clone()
                h[:, patch[1]] = patch[2]
            hs.append(h)
        return tuple(hs)


def load_fa(path: str, args) -> FANet:
    """fa:<ckpt or run dir> -> FANet, rebuilt exactly as v6_eval does."""
    import types
    from midi_adapter.v6_eval import load_v6_adapter
    if os.path.isdir(path):
        from midi_adapter.cp_results_table import best_ckpt
        ck = best_ckpt(path)
        if ck is None:
            raise SystemExit(f'no monitored checkpoint in {path}')
        path = ck
    print(f'    {path}')
    ns = types.SimpleNamespace(
        model_size=args.model_size, adapter_rank=args.adapter_rank, n_skip=1,
        rule_mode=args.rule_mode, rule_view=args.rule_view,
        beats_per_chord=BAR, minor_pattern=args.minor_pattern, base_ckpt=args.base_ckpt)
    return FANet(load_v6_adapter(path, ns))


def load_net(spec: str, model_size: int, args=None):
    if spec.startswith('fa:'):
        return load_fa(spec[3:], args)
    if spec.startswith('random:'):
        torch.manual_seed(int(spec.split(':', 1)[1]))
        return RoFormerSymbolicTransformer(size=model_size)
    path = spec
    if os.path.isdir(spec):
        from midi_adapter.cp_results_table import best_ckpt
        path = best_ckpt(spec)
        if path is None:
            raise SystemExit(f'no monitored checkpoint in {spec}')
    net = RoFormerSymbolicTransformer(size=model_size)
    st = torch.load(path, map_location='cpu')
    net.load_state_dict(st.get('state_dict', st), strict=True)
    print(f'    {path}')
    return net


def proc(net, raw):
    return net.preprocess(raw.long(), torch.zeros(len(raw), dtype=torch.long,
                                                  device=raw.device))


@torch.no_grad()
def run_global(net, h, patch=None, rule=None):
    """Global transformer over prebuilt inputs h (B, T, H) (sos first).

    patch = (layer, pos, values (B, H)): overwrite that layer's output at
    position pos before the layers above read it (layer 0 = the input
    sequence). Returns the tuple of hidden states, 0..L. rule is used by
    FANet only (see there)."""
    if isinstance(net, FANet):
        return net.run_global(h, patch, rule)
    handle = None
    if patch is not None:
        layer, pos, val = patch
        if layer == 0:
            h = h.clone()
            h[:, pos] = val
        else:
            def hook(mod, inp, out):
                o = out[0] if isinstance(out, tuple) else out
                o[:, pos] = val
                return out
            handle = net.model.layer[layer - 1].register_forward_hook(hook)
    try:
        out = net.model(h, attention_mask=net.buffered_future_mask(h),
                        output_hidden_states=True, return_dict=True)
    finally:
        if handle is not None:
            handle.remove()
    return out.hidden_states


@torch.no_grad()
def global_pass(net, ctx_proc, patch=None, rule=None):
    """Hidden states (B, T+1, H) per layer, 0..L, over sos + the context steps."""
    B, T, _ = ctx_proc.shape
    h, _ = net.local_encode(ctx_proc)
    h = h.view(B, T, -1)
    sos = net.global_sos.view(1, 1, -1).expand(B, 1, -1)
    return run_global(net, torch.cat([sos, h], dim=1), patch, rule)


@torch.no_grad()
def bar_nll(net, ctx_proc, cand_proc, patch=None, chunk=2048, rule=None):
    """(B, 24) teacher-forced NLL of each candidate's WHOLE next bar.

    ctx_proc (B, T, S); cand_proc (B, 24, 16, S). The global sequence is
    sos + context + candidate steps 0..14, so positions T..T+15 predict the
    candidate's 16 steps; position T (the pre-downbeat step) depends only on
    the context, which is where a patch goes. Pad tokens are ignored, as in
    training. A patch value (B, H) is shared by the base's 24 candidates."""
    B, T, S = ctx_proc.shape
    C = cand_proc.shape[1]
    hc, _ = net.local_encode(ctx_proc)
    hc = hc.view(B, 1, T, -1).expand(B, C, T, -1).reshape(B * C, T, -1)
    hk, ek = net.local_encode(cand_proc.reshape(B * C, BAR, S))
    hk = hk.view(B * C, BAR, -1)
    sos = net.global_sos.view(1, 1, -1).expand(B * C, 1, -1)
    h = torch.cat([sos, hc, hk[:, :-1]], dim=1)          # (B*C, T+16, H)
    if patch is not None:
        layer, pos, val = patch
        patch = (layer, pos, val.repeat_interleave(C, dim=0))
    if rule is not None:
        rule = tuple(r.repeat_interleave(C, dim=0) for r in rule)
    g = run_global(net, h, patch, rule)[-1][:, T:]              # (B*C, 16, H)
    g = g.reshape(B * C * BAR, -1)
    tgt = cand_proc.reshape(B * C * BAR, S)
    nll = torch.empty(B * C * BAR, device=g.device)
    for a in range(0, len(g), chunk):
        logits = net.local_decode(g[a:a + chunk], ek[a:a + chunk])
        y = tgt[a:a + chunk]
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1),
                             ignore_index=net.tokenizer.pad_token, reduction='none')
        nll[a:a + chunk] = ce.view(len(y), S).sum(-1)
    return nll.view(B, C, BAR).sum(-1)


@torch.no_grad()
def downbeat_nll(net, h_last, cand_proc):
    """(B, 24) NLL of each candidate downbeat step given the global state.

    h_last (B, H); cand_proc (B, 24, S) preprocessed candidate steps."""
    B, C, S = cand_proc.shape
    flat = cand_proc.reshape(B * C, 1, S)
    _, emb = net.local_encode(flat)                 # (B*C, S, H)
    hr = h_last.repeat_interleave(C, dim=0)
    logits = net.local_decode(hr, emb)               # (B*C, S, V)
    nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(),
                          flat.reshape(-1), reduction='none')
    return nll.view(B, C, S).sum(-1)


def candidates(net, next_bars, rules, device):
    """(B, 24, S) preprocessed downbeat steps of each next bar, re-voiced."""
    steps = []
    for bar, r in zip(next_bars, rules):
        steps.append(torch.stack([candidate_bar(bar, r, c)[0] for c in range(N_CHORDS)]))
    raw = torch.stack(steps).to(device)              # (B, 24, P*4)
    B = raw.shape[0]
    return proc(net, raw.view(B * N_CHORDS, 1, -1)).view(B, N_CHORDS, -1)


def bar_candidates(net, next_bars, rules, device):
    """(B, 24, 16, S) preprocessed whole next bars, re-voiced to each chord."""
    bars = []
    for bar, r in zip(next_bars, rules):
        bars.append(torch.stack([candidate_bar(bar, r, c) for c in range(N_CHORDS)]))
    raw = torch.stack(bars).to(device)               # (B, 24, 16, P*4)
    B = raw.shape[0]
    out = proc(net, raw.view(B * N_CHORDS, BAR, -1))
    return out.view(B, N_CHORDS, BAR, -1)


def n_pitch_classes(steps: torch.Tensor) -> int:
    """Distinct pitch classes among the pitched (non-drum, non-pad) notes."""
    x = steps.long().view(-1, 4)
    prog, pitch = x[:, 0], x[:, 1]
    pitched = (pitch != 255) & (prog != 254) & (prog != 127)
    return int(torch.unique(pitch[pitched] % 12).numel())


def credit(nll: torch.Tensor, target: list, eps: float = 1e-3) -> list:
    """Per row: 1/k if target is among the k candidates within eps nats of
    the best, else 0. Identical candidates (a thin downbeat) score the same,
    and an argmin would hand the win to whichever comes first in the list."""
    best = nll.min(-1, keepdim=True).values
    tied = (nll - best) < eps                          # (B, 24)
    k = tied.sum(-1)
    return [float(tied[j, t]) / float(k[j]) for j, t in enumerate(target)]


def is_tie(nll: torch.Tensor, eps: float = 1e-3) -> list:
    """Per row: the two best candidates are within eps nats (no preference)."""
    top2 = torch.topk(-nll, 2, dim=-1).values
    return ((top2[:, 0] - top2[:, 1]) < eps).int().tolist()


# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    p.add_argument('--data_prefix', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--model', action='append', required=True,
                   help='NAME=SPEC; SPEC is a .ckpt, a run dir, random:SEED, or '
                        'fa:<ckpt or run dir> for our functional-alignment models')
    p.add_argument('--model_size', type=int, default=1)
    p.add_argument('--ctx_bars', type=int, default=3,
                   help='context bars before the predicted downbeat')
    p.add_argument('--per_span', type=int, default=2)
    p.add_argument('--max_spans', type=int, default=0, help='per split; 0 = all')
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--minor_pattern', default='harmonic')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--readout', choices=['downbeat', 'bar', 'both'], default='both',
                   help='score the 24 candidates on the downbeat step only, the whole '
                        'next bar (16 steps, teacher-forced), or both')
    p.add_argument('--bar_batch', type=int, default=8,
                   help='pairs per batch for the whole-bar readout (x24 sequences)')
    p.add_argument('--foreign', action='store_true',
                   help='copy-free pairs: phase sources from another piece, candidates '
                        're-voice a bar from a third piece (see make_pairs_foreign)')
    p.add_argument('--patch_steps', choices=['last', 'all', 'both'], default='last',
                   help='patch the last context step only, every context step at '
                        'the layer, or both (doubles the patched passes)')
    p.add_argument('--base_ckpt', default=None,
                   help='pretrained base model, for fa: models (their host)')
    p.add_argument('--rule_mode', default='chord_compiled', help='fa: models, as trained')
    p.add_argument('--rule_view', default='root_next', help='fa: models, as trained')
    p.add_argument('--adapter_rank', type=int, default=256, help='fa: models, as trained')
    p.add_argument('--allow_cpu', action='store_true')
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cpu' and not args.allow_cpu:
        raise SystemExit('no CUDA device visible to torch; pass --allow_cpu to run anyway')
    os.makedirs(args.out_dir, exist_ok=True)
    rule = ChordTracrRuleModel(rule_mode='period4', minor_pattern=args.minor_pattern)
    print(f'pairs from {args.data_prefix}, {args.ctx_bars} context bars')
    pairs = (make_pairs_foreign if args.foreign else make_pairs)(
        args.data_prefix, rule, args.ctx_bars, args.per_span,
                       args.max_spans, args.seed)
    modes = ['last', 'all'] if args.patch_steps == 'both' else [args.patch_steps]
    pos = args.ctx_bars * BAR                         # predicts the downbeat

    readouts = ['downbeat', 'bar'] if args.readout == 'both' else [args.readout]
    for q in pairs:                                   # thin-bar diagnostics
        q['npc_downbeat'] = n_pitch_classes(q['base_cand'][0])
        q['npc_bar'] = n_pitch_classes(q['base_cand'])

    rows = []
    for item in args.model:
        name, spec = item.split('=', 1)
        print(f'  {name}:')
        net = load_net(spec, args.model_size, args).to(device).eval()
        is_fa = isinstance(net, FANet)
        L1 = net.num_layers + 1
        for ro in readouts:
            bs = args.batch_size if ro == 'downbeat' else args.bar_batch
            if ro == 'downbeat':
                cands = candidates
                score = lambda ctx, hid, cand, patch=None, rule=None: downbeat_nll(
                    net, (hid if hid is not None and patch is None
                          else global_pass(net, ctx, patch=patch, rule=rule))[-1][:, pos], cand)
            else:
                cands = bar_candidates
                score = lambda ctx, hid, cand, patch=None, rule=None: bar_nll(
                    net, ctx, cand, patch=patch, rule=rule)
            print(f'    readout {ro}', flush=True)
            for a in range(0, len(pairs), bs):
                ch = pairs[a:a + bs]
                b_ctx = proc(net, torch.stack([q['base'] for q in ch]).to(device))
                s_ctx = proc(net, torch.stack([q['src'] for q in ch]).to(device))
                b_cand = cands(net, [q['base_cand'] for q in ch],
                               [q.get('base_cand_chord', q['base_rule']) for q in ch], device)
                s_cand = cands(net, [q['src_cand'] for q in ch],
                               [q.get('src_cand_chord', q['src_rule']) for q in ch], device)
                # rule-model input (FANet only): tonic and window start bar
                ru = lambda key, off: (
                    torch.tensor([q[key] for q in ch], device=device),
                    torch.tensor([q[off] for q in ch], device=device))
                r_b, r_s = ru('tonic', 'base_off'), ru('src_tonic', 'src_off')
                hb = global_pass(net, b_ctx, rule=r_b)
                hs = global_pass(net, s_ctx, rule=r_s)
                nb = score(b_ctx, hb, b_cand, rule=r_b)            # (B, 24)
                ns = score(s_ctx, hs, s_cand, rule=r_s)
                lp0 = F.log_softmax(-nb, -1)
                base_pred, src_pred = nb.argmin(-1).tolist(), ns.argmin(-1).tolist()
                base_tie = is_tie(nb)
                base_cr = credit(nb, [q['base_rule'] for q in ch])
                src_cr = credit(ns, [q['src_rule'] for q in ch])
                # full swap: the base's candidates scored after the SOURCE
                # context. The ceiling for any patch, and the real-bar control:
                # the unedited real bar is the base's rule candidate, so if it
                # still wins here, the model prefers it for being real.
                nf = score(s_ctx, hs, b_cand, rule=r_s)
                # rule swap (FANet only): A's input, B's rule-model input.
                # Does the choice follow the rule model?
                if is_fa:
                    nr = score(b_ctx, None, b_cand, rule=r_s)
                    rule_cf = credit(nr, [q['cf'] for q in ch])
                else:
                    rule_cf = [float('nan')] * len(ch)
                full_cf = credit(nf, [q['cf'] for q in ch])
                full_stay = credit(nf, [q['base_rule'] for q in ch])
                # chord-root-only credit for the unpatched base
                root_ok = [float(chord_root(int(nb[j].argmin())) == chord_root(q['base_rule']))
                           for j, q in enumerate(ch)]
                for steps, layer in [(m, l) for m in modes for l in range(L1)]:
                    # last: one vector (last context step); all: every context
                    # step (sos .. last) at that layer
                    pp = pos if steps == 'last' else slice(0, pos + 1)
                    npt = score(b_ctx, None, b_cand, patch=(layer, pp, hs[layer][:, pp]),
                                rule=r_b)
                    lp = F.log_softmax(-npt, -1)
                    pred = npt.argmin(-1).tolist()
                    cf_cr = credit(npt, [q['cf'] for q in ch])
                    for j, q in enumerate(ch):
                        rows.append(dict(
                            model=name, readout=ro, steps=steps, type=q['type'], layer=layer,
                            tonic=CHORD_NAMES[q['tonic']], heldout=q['heldout'],
                            split=q['split'], span=q['span'], shift=q['shift'],
                            base_off=q['base_off'], src_off=q['src_off'],
                            npc_downbeat=q['npc_downbeat'], npc_bar=q['npc_bar'],
                            base_tie=base_tie[j],
                            base_rule=CHORD_NAMES[q['base_rule']],
                            cf=CHORD_NAMES[q['cf']],
                            base_pred=CHORD_NAMES[base_pred[j]],
                            src_pred=CHORD_NAMES[src_pred[j]],
                            patched_pred=CHORD_NAMES[pred[j]],
                            base_ok=base_cr[j], src_ok=src_cr[j], iia=cf_cr[j],
                            base_root_ok=root_ok[j],
                            full_cf=full_cf[j], full_stay=full_stay[j], rule_cf=rule_cf[j],
                            dlogp=float(lp[j, q['cf']] - lp0[j, q['cf']])))
                if (a // bs) % 20 == 0:
                    print(f'    {a + len(ch)}/{len(pairs)} pairs', flush=True)
        del net
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    out = os.path.join(args.out_dir, 'pairs.csv')
    with open(out, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f'wrote {out}')

    groups = collections.defaultdict(list)
    for r in rows:
        for part in ('all', 'held-out' if r['heldout'] else 'trained'):
            groups[(r['model'], r['readout'], r['steps'], r['type'], part, r['layer'])].append(r)
    summ = []
    for (m, ro, stp, t, part, layer), rs in sorted(groups.items()):
        cond = [r for r in rs if r['base_ok'] == 1 and r['src_ok'] == 1]
        summ.append(dict(model=m, readout=ro, steps=stp, type=t, part=part, layer=layer, n=len(rs),
                         base_acc=np.mean([r['base_ok'] for r in rs]),
                         base_tie=np.mean([r['base_tie'] for r in rs]),
                         thin_downbeat=np.mean([r['npc_downbeat'] < 3 for r in rs]),
                         empty_downbeat=np.mean([r['npc_downbeat'] == 0 for r in rs]),
                         src_acc=np.mean([r['src_ok'] for r in rs]),
                         base_root_acc=np.mean([r['base_root_ok'] for r in rs]),
                         full_cf=np.mean([r['full_cf'] for r in rs]),
                         full_stay=np.mean([r['full_stay'] for r in rs]),
                         rule_cf=np.mean([r['rule_cf'] for r in rs]),
                         iia=np.mean([r['iia'] for r in rs]),
                         n_cond=len(cond),
                         iia_cond=np.mean([r['iia'] for r in cond]) if cond else np.nan,
                         dlogp=np.mean([r['dlogp'] for r in rs])))
    out2 = os.path.join(args.out_dir, 'summary.csv')
    with open(out2, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(summ[0]))
        wr.writeheader()
        wr.writerows(summ)
    print(f'wrote {out2}\n')

    print('IIA by layer (all tonics); base_acc = unpatched model picks the rule chord;')
    print('tie = unpatched best two candidates within 1e-3 nats')
    for ro in readouts:
        print(f'readout {ro}')
        for m, stp in [(m, st) for m in dict.fromkeys(r['model'] for r in rows) for st in modes]:
            for t in ('key', 'phase', 'phase_after_I'):
                ss = [s for s in summ if s['model'] == m and s['readout'] == ro
                      and s['steps'] == stp and s['type'] == t and s['part'] == 'all']
                if not ss:
                    continue
                print(f'  {m:<9}{stp:<5}{t:<14} base_acc {ss[0]["base_acc"]:.2f}  src_acc {ss[0]["src_acc"]:.2f}  '
                      f'root {ss[0]["base_root_acc"]:.2f}  tie {ss[0]["base_tie"]:.2f}  '
                      f'full swap -> cf {ss[0]["full_cf"]:.2f} / stays {ss[0]["full_stay"]:.2f}  '
                      f'n {ss[0]["n"]}  IIA: '
                      + ' '.join(f'{s["iia"]:.2f}' for s in ss))
    s0 = [s for s in summ if s['part'] == 'all' and s['layer'] == 0 and s['steps'] == modes[0]]
    if s0:
        print(f'downbeats with <3 pitch classes: {s0[0]["thin_downbeat"]:.2f}, '
              f'with none: {s0[0]["empty_downbeat"]:.2f} (key pairs, all tonics)')
    print('\nBehaviour, trained / held-out tonics (unpatched base_acc; full swap -> cf)')
    for ro in readouts:
        for m in dict.fromkeys(r['model'] for r in rows):
            for t in ('key', 'phase', 'phase_after_I'):
                g = {s['part']: s for s in summ if s['model'] == m and s['readout'] == ro
                     and s['type'] == t and s['layer'] == 0 and s['steps'] == modes[0]}
                if 'trained' in g and 'held-out' in g:
                    tr, ho = g['trained'], g['held-out']
                    print(f'  {ro:<9}{m:<9}{t:<14} acc {tr["base_acc"]:.2f} / {ho["base_acc"]:.2f}   '
                          f'full->cf {tr["full_cf"]:.2f} / {ho["full_cf"]:.2f}'
                          + ('' if np.isnan(tr['rule_cf']) else
                             f'   rule swap->cf {tr["rule_cf"]:.2f} / {ho["rule_cf"]:.2f}'))

if __name__ == '__main__':
    main()
