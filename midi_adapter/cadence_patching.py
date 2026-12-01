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
  base_acc   unpatched base predicts its rule chord (the model's own knowledge)
  src_acc    unpatched source predicts its rule chord
  iia        patched base predicts the counterfactual chord
  iia_cond   the same, over pairs where base_acc and src_acc both hold
  dlogp      mean change in log p(counterfactual) under the 24-way softmax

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
                                  cf=cad(st, b_ph), shift=d, **common))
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
                                          cf=cad(tonic, s_ph), shift=t - s, **common))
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
                                      cf=cad(tonic, s_ph), shift=ss - bs, **common))
        c = collections.Counter(p['type'] for p in pairs[n0:])
        print(f'  {split}: {len(idx)} spans -> ' + ', '.join(f'{k} {v}' for k, v in sorted(c.items())))
    return pairs


# ---------------------------------------------------------------------------
# Model pieces
# ---------------------------------------------------------------------------

def load_net(spec: str, model_size: int) -> RoFormerSymbolicTransformer:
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
def global_pass(net, ctx_proc, patch=None):
    """Hidden states (B, T+1, H) per layer, 0..L, over sos + the context steps.

    patch = (layer, pos, values (B, H)): overwrite that layer's output at
    position pos before the layers above read it (layer 0 = the input
    sequence). Returns the tuple of hidden states."""
    B, T, _ = ctx_proc.shape
    h, _ = net.local_encode(ctx_proc)
    h = h.view(B, T, -1)
    sos = net.global_sos.view(1, 1, -1).expand(B, 1, -1)
    h = torch.cat([sos, h], dim=1)                 # position t sees steps < t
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


# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    p.add_argument('--data_prefix', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--model', action='append', required=True,
                   help='NAME=SPEC; SPEC is a .ckpt, a run dir, or random:SEED')
    p.add_argument('--model_size', type=int, default=1)
    p.add_argument('--ctx_bars', type=int, default=3,
                   help='context bars before the predicted downbeat')
    p.add_argument('--per_span', type=int, default=2)
    p.add_argument('--max_spans', type=int, default=0, help='per split; 0 = all')
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--minor_pattern', default='harmonic')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--allow_cpu', action='store_true')
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cpu' and not args.allow_cpu:
        raise SystemExit('no CUDA device visible to torch; pass --allow_cpu to run anyway')
    os.makedirs(args.out_dir, exist_ok=True)
    rule = ChordTracrRuleModel(rule_mode='period4', minor_pattern=args.minor_pattern)
    print(f'pairs from {args.data_prefix}, {args.ctx_bars} context bars')
    pairs = make_pairs(args.data_prefix, rule, args.ctx_bars, args.per_span,
                       args.max_spans, args.seed)
    pos = args.ctx_bars * BAR                         # predicts the downbeat

    rows = []
    for item in args.model:
        name, spec = item.split('=', 1)
        print(f'  {name}:')
        net = load_net(spec, args.model_size).to(device).eval()
        L1 = net.num_layers + 1
        for a in range(0, len(pairs), args.batch_size):
            ch = pairs[a:a + args.batch_size]
            b_ctx = proc(net, torch.stack([q['base'] for q in ch]).to(device))
            s_ctx = proc(net, torch.stack([q['src'] for q in ch]).to(device))
            b_cand = candidates(net, [q['base_cand'] for q in ch],
                                [q['base_rule'] for q in ch], device)
            s_cand = candidates(net, [q['src_cand'] for q in ch],
                                [q['src_rule'] for q in ch], device)
            hb = global_pass(net, b_ctx)
            hs = global_pass(net, s_ctx)
            nb = downbeat_nll(net, hb[-1][:, pos], b_cand)        # (B, 24)
            ns = downbeat_nll(net, hs[-1][:, pos], s_cand)
            lp0 = F.log_softmax(-nb, -1)
            base_pred, src_pred = nb.argmin(-1).tolist(), ns.argmin(-1).tolist()
            for layer in range(L1):
                hp = global_pass(net, b_ctx, patch=(layer, pos, hs[layer][:, pos]))
                npt = downbeat_nll(net, hp[-1][:, pos], b_cand)
                lp = F.log_softmax(-npt, -1)
                pred = npt.argmin(-1).tolist()
                for j, q in enumerate(ch):
                    rows.append(dict(
                        model=name, type=q['type'], layer=layer,
                        tonic=CHORD_NAMES[q['tonic']], heldout=q['heldout'],
                        split=q['split'], span=q['span'], shift=q['shift'],
                        base_rule=CHORD_NAMES[q['base_rule']],
                        cf=CHORD_NAMES[q['cf']],
                        base_pred=CHORD_NAMES[base_pred[j]],
                        src_pred=CHORD_NAMES[src_pred[j]],
                        patched_pred=CHORD_NAMES[pred[j]],
                        base_ok=int(base_pred[j] == q['base_rule']),
                        src_ok=int(src_pred[j] == q['src_rule']),
                        iia=int(pred[j] == q['cf']),
                        dlogp=float(lp[j, q['cf']] - lp0[j, q['cf']])))
            if (a // args.batch_size) % 20 == 0:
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
            groups[(r['model'], r['type'], part, r['layer'])].append(r)
    summ = []
    for (m, t, part, layer), rs in sorted(groups.items(),
                                          key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3])):
        cond = [r for r in rs if r['base_ok'] and r['src_ok']]
        summ.append(dict(model=m, type=t, part=part, layer=layer, n=len(rs),
                         base_acc=np.mean([r['base_ok'] for r in rs]),
                         src_acc=np.mean([r['src_ok'] for r in rs]),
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

    print('IIA by layer (all tonics); base_acc = unpatched model picks the rule chord')
    for m in dict.fromkeys(r['model'] for r in rows):
        for t in ('key', 'phase', 'phase_after_I'):
            ss = [s for s in summ if s['model'] == m and s['type'] == t and s['part'] == 'all']
            if not ss:
                continue
            print(f'  {m:<9}{t:<14} base_acc {ss[0]["base_acc"]:.2f}  src_acc {ss[0]["src_acc"]:.2f}  '
                  f'n {ss[0]["n"]}  IIA: ' + ' '.join(f'{s["iia"]:.2f}' for s in ss))


if __name__ == '__main__':
    main()
