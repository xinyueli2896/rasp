"""
Mean +- sd over seeds of the v6 eval tables, for every split and model.

Reads $WORK/logs_<tag>/table_s<seed>_T<temp>.json written by v6_eval and
prints one block per split, plus a CSV with every number per seed so the
dashboard can be rebuilt from it. Standard library only.

    python -m midi_adapter.v6_seed_summary --work v6 \
        --tags v6_relative v6_parallel v6_both v6_major --seeds 1 2 3 \
        --csv v6/v6_seed_summary.csv

Metrics, all from the rule hypothesis and pooled exactly as v6_eval pools
them (chord_acc weighted by prompts per chord, chord tones by notes):
    acc        chord_acc over all tonic chords
    acc_ft     ... finetune (trained) chords
    acc_un     ... held-out chords
    acc_unM    ... held-out major chords
    acc_unm    ... held-out minor chords
    seq_un     % of held-out sequences whose EVERY generated bar is the rule chord
    ct         % chord tones, all chords
    ct_un      % chord tones, held-out chords
    seq_ft     as seq_un, on the finetune (trained) chords
    ct_ft      % chord tones, finetune chords
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys

MODELS = [('Data', 'data'), ('Pretrain', 'pretrain'), ('cp_bass_ft', 'finetune'),
          ('cp_yy_frozen', 'frozen'), ('cp_yy_lora', 'lora'),
          ('cp_yy_trainar', 'trainar'), ('cp_yy_scratch', 'scratch')]
METRICS = ['acc', 'acc_ft', 'acc_un', 'acc_unM', 'acc_unm', 'seq_un', 'ct', 'ct_un',
           'seq_ft', 'ct_ft']


def model_of(label: str) -> str | None:
    for prefix, name in MODELS:
        if label == prefix or label.startswith(prefix + '_'):
            return name
    return None


def acc(pc: dict, chords: list[str]) -> float:
    rows = [(pc[c]['rule/chord_acc'], pc[c]['n']) for c in chords if c in pc]
    n = sum(w for _, w in rows)
    return sum(v * w for v, w in rows) / n if n else math.nan


def seq(pc: dict, chords: list[str]) -> float:
    rows = [(pc[c].get('whole/rule', math.nan), pc[c]['n']) for c in chords if c in pc]
    n = sum(w for _, w in rows)
    return 100 * sum(v * w for v, w in rows) / n if n else math.nan


def ct(pc: dict, chords: list[str]) -> float:
    h = sum(sum(pc[c].get('ct_hits', [])) for c in chords if c in pc)
    n = sum(sum(pc[c].get('ct_notes', [])) for c in chords if c in pc)
    return 100 * h / n if n else math.nan


def summarise(path: str) -> tuple[dict, str]:
    with open(path) as f:
        js = json.load(f)
    unseen = js['unseen']
    out, sel = {}, ''
    for label, pc in js['per_chord'].items():
        m = model_of(label)
        if m is None:
            continue
        allc = sorted(pc)
        ft = [c for c in allc if c not in unseen]
        out[m] = {
            'acc': acc(pc, allc), 'acc_ft': acc(pc, ft), 'acc_un': acc(pc, unseen),
            'acc_unM': acc(pc, [c for c in unseen if not c.endswith('m')]),
            'acc_unm': acc(pc, [c for c in unseen if c.endswith('m')]),
            'seq_un': seq(pc, unseen), 'ct': ct(pc, allc), 'ct_un': ct(pc, unseen),
            'seq_ft': seq(pc, ft), 'ct_ft': ct(pc, ft)}
    return out, ' '.join(unseen)


def selection(work: str, tag: str, seed: int) -> str:
    """Which metric picked this seed's adapter checkpoints (from the filenames)."""
    d = os.path.join(work, f'checkpoints_{tag}')
    run = os.path.join(d, f'cp_yy_lora_{tag}_s{seed}')
    if not os.path.isdir(run):
        return '?'
    names = ' '.join(os.listdir(run))
    has_seen = bool(re.search(r'(?<!un)seen_acc=', names))
    has_unseen = 'unseen_acc=' in names
    return 'seen' if has_seen else ('UNSEEN' if has_unseen else '?')


def mean_sd(xs: list[float]) -> tuple[float, float]:
    xs = [x for x in xs if not math.isnan(x)]
    if not xs:
        return math.nan, math.nan
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else 0.0
    return m, sd


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--work', default='v6')
    p.add_argument('--tags', nargs='+',
                   default=['v6_relative', 'v6_parallel', 'v6_both', 'v6_major'])
    p.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3])
    p.add_argument('--temp', default='0')
    p.add_argument('--csv', default=None)
    args = p.parse_args()

    rows = []
    for tag in args.tags:
        per_seed, unseen, sels = {}, '', []
        for s in args.seeds:
            path = os.path.join(args.work, f'logs_{tag}', f'table_s{s}_T{args.temp}.json')
            if not os.path.exists(path):
                print(f'  missing {path}', file=sys.stderr)
                continue
            per_seed[s], unseen = summarise(path)
            sels.append(f's{s}:{selection(args.work, tag, s)}')
        if not per_seed:
            continue
        print(f'\n=== {tag}   held out: {unseen}   seeds: {" ".join(map(str, per_seed))}'
              f'   adapter ckpt selection: {" ".join(sels)}')
        print(f'{"model":<10}' + ''.join(f'{m:>15}' for m in METRICS))
        for _, model in MODELS:
            have = [per_seed[s][model] for s in per_seed if model in per_seed[s]]
            if not have:
                continue
            cells = []
            for met in METRICS:
                mu, sd = mean_sd([h[met] for h in have])
                fmt = '.1f' if met.startswith(('seq', 'ct')) else '.3f'
                cells.append(f'{format(mu, fmt)}±{format(sd, fmt)}'
                             if not math.isnan(mu) else 'nan')
            print(f'{model:<10}' + ''.join(f'{c:>15}' for c in cells)
                  + f'   (n={len(have)})')
            for s in per_seed:
                if model in per_seed[s]:
                    rows.append({'split': tag, 'seed': s, 'model': model,
                                 **{m: per_seed[s][model][m] for m in METRICS}})
    print('\nacc* = chord_acc (0-1); seq_un, ct, ct_un in %;  mean±sd over seeds.')
    print('UNSEEN selection = checkpoint chosen on the held-out keys (optimistic).')
    if args.csv and rows:
        os.makedirs(os.path.dirname(args.csv) or '.', exist_ok=True)
        with open(args.csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['split', 'seed', 'model'] + METRICS)
            w.writeheader()
            w.writerows(rows)
        print(f'wrote {args.csv}')


if __name__ == '__main__':
    main()
