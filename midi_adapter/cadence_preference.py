"""
X11: does the model itself prefer the cadence's next chord?  (no probe)

Given the real first k bars of a v6 span, the model scores 24 candidate
versions of bar k: the real bar transposed to each of the 12 roots (nearest
shift, -5..+6 semitones, drums untouched), in its own quality and with its
third flipped to the other quality. Only the harmony differs between
candidates; rhythm, voicing and instruments are the real bar's. The score is
the teacher-forced NLL of the whole bar, every token slot, as
pattern_likelihood.bar_nll computes it. The rule's candidate is the real bar
itself, CADENCE[tonic][k % 4].

Per item it records the rule chord's rank among the 24, whether it is the
argmin (top-1), the root-only top-1 (among the 12 candidates of the real
bar's quality, which are all plain transpositions, no edited thirds), and the
quality contrast (real bar against its own third-flip, e.g. harmonic V
against natural v).

Items are tagged with what makes them diagnostic:
    first_cycle   k = 1..3: no earlier cycle to copy
    after_I       the previous bar is a I, so the previous chord cannot decide
                  between IV (k % 4 == 1) and I (k % 4 == 0)
    heldout       tonic chord is one of the four held out (F#, D#m, G#, Fm)
    minor_V       minor tonic and bar k is the V: harmonic V vs natural v

Windows start at bar 0 of each span (a I), as the adapters were trained and
as v6_eval prompts them, so the adapter reads the right tonic. Trained-tonic
spans are FramedDataset's val/test rows (index % 10 < 2), which no model
trained on; every held-out span is used.

Reference rows, computed from the labels, not from a model:
    repeat_prev   predict the previous bar's chord again
    copy_4_back   predict the chord 4 bars back (needs k >= 4)
    prev_chord    the best any rule of "previous chord -> next chord" can do:
                  certain after IV and V, a coin flip after I

    python -m midi_adapter.cadence_preference \\
        --data_prefix $WORK/data/v6_chordal --base_ckpt $BASE_CKPT \\
        --model base=base \\
        --model finetune=$WORK/checkpoints_v6/cp_bass_ft_v6_s1 \\
        --model frozen=adapter:$WORK/checkpoints_v6/cp_yy_frozen_v6_s1 \\
        --model lora=adapter:$WORK/checkpoints_v6/cp_yy_lora_v6_s1 \\
        --out_dir $WORK/pref_r1
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cp_transformer import RoFormerSymbolicTransformer
from models.chord_tracr_rule_model import (
    ChordTracrRuleModel, CHORD_NAMES, N_CHORDS, chord_index, chord_root,
    chord_is_minor,
)

BAR = 16
CYCLE = 4
HOLD_OUT = ('F#', 'D#m', 'G#', 'Fm')


# ---------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------

def shift_of(src_root: int, dst_root: int) -> int:
    """Nearest transposition, in -5..+6 semitones."""
    d = (dst_root - src_root) % 12
    return d - 12 if d > 6 else d


def candidate_bar(bar: torch.Tensor, src: int, dst: int) -> torch.Tensor:
    """The raw bar (16, P*4 uint8) re-harmonised from chord src to chord dst.

    Transpose every pitched note by the root shift; then, if the quality
    differs, move the third: major -> minor lowers the major third a
    semitone, minor -> major raises the minor third. Drums, pads and EOS slots
    are untouched. A note pushed outside 0..127 moves an octave back in.
    """
    out = bar.clone().long().view(BAR, -1, 4)
    prog, pitch = out[..., 0], out[..., 1]
    pitched = (pitch != 255) & (prog != 254) & (prog != 127)
    d = shift_of(chord_root(src), chord_root(dst))
    p = torch.where(pitched, pitch + d, pitch)
    if chord_is_minor(src) != chord_is_minor(dst):
        rel = (p - chord_root(dst)) % 12
        if chord_is_minor(dst):          # major third (4) -> minor third (3)
            p = torch.where(pitched & (rel == 4), p - 1, p)
        else:                            # minor third (3) -> major third (4)
            p = torch.where(pitched & (rel == 3), p + 1, p)
    p = torch.where(pitched & (p > 127), p - 12, p)
    p = torch.where(pitched & (p < 0), p + 12, p)
    out[..., 1] = p
    return out.view(BAR, -1).to(bar.dtype)


# ---------------------------------------------------------------------------
# Items
# ---------------------------------------------------------------------------

def load_items(prefix: str, rule: ChordTracrRuleModel, n_bars: int,
               max_spans: int, seed: int):
    held = {CHORD_NAMES.index(n) for n in HOLD_OUT}
    rng = np.random.default_rng(seed)
    items = []
    for split in ('finetune', 'unseen'):
        path = f'{prefix}_{split}.pt'
        if not os.path.exists(path):
            continue
        data = torch.load(path, weights_only=True)
        length = torch.load(f'{prefix}_{split}.length.pt', weights_only=True)
        chords = torch.load(f'{prefix}_{split}.chords.pt', weights_only=True)
        start = (torch.cumsum(length, 0) - length).tolist()
        idx = [i for i in range(len(length))
               if int(length[i]) >= n_bars * BAR
               and (split == 'unseen' or i % 10 < 2)]
        if max_spans and len(idx) > max_spans:
            idx = sorted(rng.choice(idx, max_spans, replace=False).tolist())
        for i in idx:
            tonic = int(chords[i])
            win = data[start[i]:start[i] + n_bars * BAR]
            cad = [int(rule.cadence[tonic, b % CYCLE]) for b in range(n_bars)]
            for k in range(1, n_bars):
                items.append(dict(
                    split=split, span=i, tonic=tonic, k=k, phase=k % CYCLE,
                    rule=cad[k], prev=cad[k - 1],
                    back4=cad[k - 4] if k >= 4 else -1,
                    heldout=int(tonic in held),
                    first_cycle=int(k <= 3),
                    after_I=int(k % CYCLE in (0, 1)),
                    minor_V=int(chord_is_minor(tonic) and k % CYCLE == 2),
                    win=win))
        print(f'  {split}: {len(idx)} spans -> {sum(1 for it in items if it["split"] == split)} items')
    return items


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def load_model(name: str, spec: str, args):
    """(model, is_adapter). spec: 'base', 'random:SEED', a checkpoint or run
    directory (a host without adapter), or 'adapter:<run dir or ckpt>'."""
    from midi_adapter.cp_results_table import best_ckpt
    if spec.startswith('adapter:'):
        from midi_adapter.v6_eval import load_v6_adapter
        path = spec.split(':', 1)[1]
        if os.path.isdir(path):
            path = best_ckpt(path)
        ns = types.SimpleNamespace(
            model_size=args.model_size, adapter_rank=args.adapter_rank,
            n_skip=args.n_skip, rule_mode=args.rule_mode, rule_view=args.rule_view,
            beats_per_chord=BAR, minor_pattern=args.minor_pattern,
            base_ckpt=args.base_ckpt)
        print(f'  {name}: adapter {path}')
        return load_v6_adapter(path, ns), True
    net = RoFormerSymbolicTransformer(size=args.model_size)
    if spec.startswith('random:'):
        torch.manual_seed(int(spec.split(':', 1)[1]))
        net = RoFormerSymbolicTransformer(size=args.model_size)
        print(f'  {name}: random init')
        return net, False
    path = args.base_ckpt if spec == 'base' else spec
    if os.path.isdir(path):
        path = best_ckpt(path)
    st = torch.load(path, map_location='cpu')
    net.load_state_dict(st.get('state_dict', st), strict=True)
    print(f'  {name}: {path}')
    return net, False


@torch.no_grad()
def bar_nll_rows(model, x_proc: torch.Tensor, k: int) -> torch.Tensor:
    """(B,) summed NLL of every token of bar k, teacher-forced."""
    B, T, S = x_proc.shape
    logits = model(x_proc).reshape(B, T, S, -1)
    lo, hi = k * BAR, (k + 1) * BAR
    lg = logits[:, lo:hi].float()
    tg = x_proc[:, lo:hi]
    nll = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tg.reshape(-1),
                          reduction='none').view(B, -1)
    return nll.sum(1)


def score_items(model, items, base_net, device, items_per_batch: int):
    """Fill item['nll'] (24,) for one model."""
    by_k = {}
    for it in items:
        by_k.setdefault(it['k'], []).append(it)
    for k, group in sorted(by_k.items()):
        for a in range(0, len(group), items_per_batch):
            chunk = group[a:a + items_per_batch]
            rows = []
            for it in chunk:
                ctx = it['win'][:k * BAR]
                bar = it['win'][k * BAR:(k + 1) * BAR]
                for c in range(N_CHORDS):
                    rows.append(torch.cat([ctx, candidate_bar(bar, it['rule'], c)]))
            raw = torch.stack(rows).to(device)
            x = base_net.preprocess(raw.long(), torch.zeros(len(raw), dtype=torch.long,
                                                            device=device))
            nll = bar_nll_rows(model, x, k).view(len(chunk), N_CHORDS).cpu().numpy()
            for it, n in zip(chunk, nll):
                it['nll'] = n


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def item_metrics(it):
    n, r = it['nll'], it['rule']
    same_q = [c for c in range(N_CHORDS) if chord_is_minor(c) == chord_is_minor(r)]
    flip = chord_index(chord_root(r), not chord_is_minor(r))
    others = np.delete(n, r)
    return dict(rank=int((n < n[r]).sum()) + 1,
                top1=int(n.argmin() == r),
                root_top1=int(min(same_q, key=lambda c: n[c]) == r),
                quality_ok=int(n[r] < n[flip]),
                margin=float(others.min() - n[r]))


SLICES = [
    ('all', lambda it: True),
    ('first cycle (k<=3)', lambda it: it['first_cycle']),
    ('after I', lambda it: it['after_I']),
    ('after I, first cycle', lambda it: it['after_I'] and it['first_cycle']),
    ('held-out tonics', lambda it: it['heldout']),
    ('held-out, after I', lambda it: it['heldout'] and it['after_I']),
    ('trained tonics', lambda it: not it['heldout']),
    ('minor V (quality)', lambda it: it['minor_V']),
]


def reference_top1(it):
    rep = int(it['prev'] == it['rule'])
    copy = int(it['back4'] == it['rule']) if it['back4'] >= 0 else np.nan
    # prev chord -> next chord: certain unless the previous bar is a I
    prev_rule = 0.5 if it['after_I'] else 1.0
    return dict(repeat_prev=rep, copy_4_back=copy, prev_chord=prev_rule)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    p.add_argument('--data_prefix', required=True)
    p.add_argument('--base_ckpt', required=True)
    p.add_argument('--model', action='append', required=True,
                   help="NAME=SPEC; SPEC is 'base', random:SEED, a host checkpoint "
                        "or run dir, or adapter:<run dir or ckpt>")
    p.add_argument('--out_dir', required=True)
    p.add_argument('--n_bars', type=int, default=8)
    p.add_argument('--max_spans', type=int, default=0, help='per split; 0 = all')
    p.add_argument('--items_per_batch', type=int, default=4)
    p.add_argument('--model_size', type=int, default=1)
    p.add_argument('--adapter_rank', type=int, default=256)
    p.add_argument('--n_skip', type=int, default=1)
    p.add_argument('--rule_mode', default='chord', choices=['chord', 'chord_compiled'])
    p.add_argument('--rule_view', default='root_next')
    p.add_argument('--minor_pattern', default='harmonic')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--allow_cpu', action='store_true')
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cpu' and not args.allow_cpu:
        raise SystemExit('no CUDA device visible to torch; pass --allow_cpu to run anyway')
    os.makedirs(args.out_dir, exist_ok=True)
    rule = ChordTracrRuleModel(rule_mode='period4', minor_pattern=args.minor_pattern)
    print(f'items from {args.data_prefix}, {args.n_bars}-bar windows from bar 0')
    items = load_items(args.data_prefix, rule, args.n_bars, args.max_spans, args.seed)
    base_net = RoFormerSymbolicTransformer(size=args.model_size).to(device)  # preprocess only

    # sanity: the rule candidate must be the real bar, byte for byte
    it = items[0]
    bar = it['win'][it['k'] * BAR:(it['k'] + 1) * BAR]
    assert torch.equal(candidate_bar(bar, it['rule'], it['rule']), bar)

    rows, names = [], []
    for item in args.model:
        name, spec = item.split('=', 1)
        model, is_ad = load_model(name, spec, args)
        model = model.to(device).eval()
        score_items(model, items, base_net, device, args.items_per_batch)
        names.append(name)
        for it in items:
            m = item_metrics(it)
            rows.append(dict(model=name, split=it['split'], span=it['span'],
                             tonic=CHORD_NAMES[it['tonic']], k=it['k'],
                             rule=CHORD_NAMES[it['rule']],
                             pred=CHORD_NAMES[int(it['nll'].argmin())],
                             heldout=it['heldout'], first_cycle=it['first_cycle'],
                             after_I=it['after_I'], minor_V=it['minor_V'], **m))
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        print(f'  {name}: scored {len(items)} items')

    out = os.path.join(args.out_dir, 'items.csv')
    with open(out, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f'wrote {out}')

    # --- summary ---------------------------------------------------------
    summ = []
    for sl_name, sel in SLICES:
        its = [it for it in items if sel(it)]
        if not its:
            continue
        refs = [reference_top1(it) for it in its]
        line = dict(slice=sl_name, n=len(its), chance=1 / N_CHORDS,
                    repeat_prev=np.mean([r['repeat_prev'] for r in refs]),
                    copy_4_back=np.nanmean([r['copy_4_back'] for r in refs])
                    if any(it['back4'] >= 0 for it in its) else np.nan,
                    prev_chord=np.mean([r['prev_chord'] for r in refs]))
        for name in names:
            mr = [r for r in rows if r['model'] == name and sel(r)]
            key = 'quality_ok' if sl_name.startswith('minor V') else 'top1'
            line[name] = np.mean([r[key] for r in mr])
            line[name + '_rank'] = np.mean([r['rank'] for r in mr])
        summ.append(line)

    out2 = os.path.join(args.out_dir, 'summary.csv')
    with open(out2, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(summ[0]))
        wr.writeheader()
        wr.writerows(summ)
    print(f'wrote {out2}\n')
    print('rule chord top-1 among 24 candidates (minor V row: harmonic V beats natural v)')
    head = f'{"slice":<24}{"n":>6}' + ''.join(f'{n:>10}' for n in names) + \
        f'{"prev":>8}{"copy4":>8}{"chance":>8}'
    print(head)
    for s in summ:
        print(f'{s["slice"]:<24}{s["n"]:>6}' + ''.join(f'{s[n]:>10.3f}' for n in names)
              + f'{s["prev_chord"]:>8.3f}'
              + (f'{s["copy_4_back"]:>8.3f}' if not np.isnan(s['copy_4_back']) else f'{"-":>8}')
              + f'{s["chance"]:>8.3f}')


if __name__ == '__main__':
    main()
