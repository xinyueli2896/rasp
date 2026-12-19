"""X11 r5_fa figure: our functional-alignment models (frozen, LoRA, trainar)
next to the pretrained base and finetune baseline from r4, on the same pairs.

usage: python midi_adapter/plot_x11_fa.py <r5_fa pairs.csv> <out prefix>
(a) behaviour, (b-d) IIA by layer (all tonics), (e) rule swap.
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# r4 numbers for base / finetune (trained, held-out), as in plot_x11_patching.py
R4_SPLIT = {
    'base': {'key': ([.06, .05, .05, .05, .06, .08, .09, .12, .21, .27, .32, .36, .39],
                     [.07, .06, .07, .07, .07, .08, .09, .13, .22, .28, .34, .41, .41]),
             'phase': ([.13, .13, .15, .15, .17, .20, .26, .29, .34, .32, .32, .30, .33],
                       [.16, .17, .18, .18, .19, .24, .29, .31, .36, .36, .35, .31, .36]),
             'after_I': ([.15, .15, .15, .16, .18, .23, .28, .33, .37, .37, .37, .35, .37],
                         [.18, .18, .19, .19, .20, .25, .31, .36, .38, .40, .39, .38, .41])},
    'finetune': {'key': ([.05, .06, .06, .06, .08, .09, .12, .14, .19, .23, .26, .30, .33],
                         [.04, .05, .05, .05, .06, .07, .11, .14, .20, .23, .25, .32, .34]),
                 'phase': ([.06, .06, .06, .07, .08, .11, .15, .19, .20, .19, .19, .19, .24],
                           [.09, .10, .09, .09, .09, .15, .21, .23, .24, .27, .25, .28, .32]),
                 'after_I': ([.07, .07, .07, .07, .08, .12, .15, .20, .23, .22, .22, .20, .22],
                             [.10, .11, .11, .11, .12, .16, .19, .25, .26, .27, .25, .23, .27])}}
W_TR = 832 / 1184  # trained share of pairs (same for every pair type)
R4_BEH = {'base': {'any': (.36, .37), 'after_I': (.36, .39)},
          'finetune': {'any': (.26, .28), 'after_I': (.19, .21)}}
FA = ('frozen', 'lora', 'trainar')
MODELS = ('base', 'finetune') + FA
MC = {'base': '#257de0', 'finetune': '#f47230', 'frozen': '#1a9e6e', 'lora': '#8a4fd1',
      'trainar': '#c2477f'}
MLAB = {'base': 'Pretrained base', 'finetune': 'Finetune baseline', 'frozen': 'FA frozen',
        'lora': 'FA LoRA', 'trainar': 'FA trainar'}
INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2})


def clean(ax):
    ax.grid(axis='y', color=GRID); ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


p = pd.read_csv(sys.argv[1])
p['t'] = p['type'].replace({'phase_after_I': 'after_I'})
p0 = p[p.layer == 0]
beh, iia = {m: R4_BEH[m] for m in R4_BEH}, {}
for m in ('base', 'finetune'):
    iia[m] = {t: W_TR * np.array(tr) + (1 - W_TR) * np.array(ho)
              for t, (tr, ho) in R4_SPLIT[m].items()}
for m in FA:
    q = p0[p0.model == m]
    beh[m] = {'any': tuple(q[q.heldout == h].base_ok.mean() for h in (0, 1)),
              'after_I': tuple(q[(q.t == 'after_I') & (q.heldout == h)].base_ok.mean()
                               for h in (0, 1))}
    iia[m] = {t: p[(p.model == m) & (p.t == t)].groupby('layer').iia.mean().values
              for t in ('key', 'phase', 'after_I')}

fig, axes = plt.subplots(1, 5, figsize=(19, 4.2), gridspec_kw={'width_ratios': [1.3, 1, 1, 1, 1.1]})
ax = axes[0]
w = 0.17
for k, m in enumerate(MODELS):
    for x, g in enumerate(('any', 'after_I')):
        tr, ho = beh[m][g]
        xx = x + (k - 2) * w
        ax.bar(xx - w * 0.23, tr, w * 0.44, color=MC[m], zorder=2)
        ax.bar(xx + w * 0.23, ho, w * 0.44, color=MC[m], alpha=0.45, hatch='///', edgecolor='white',
               lw=0, zorder=2)
        for dx, v in ((-w * 0.23, tr), (w * 0.23, ho)):
            ax.text(xx + dx, v + 0.01, f'{v:.2f}', ha='center', va='bottom', fontsize=6,
                    color=INK, rotation=90)
ax.set_xticks([0, 1]); ax.set_xticklabels(['Any bar', 'After tonic chord'])
ax.set_ylim(0, 0.7); ax.set_ylabel('Picks the rule chord (of 24)')
ax.set_title('a   Behavioural test', loc='left', fontsize=10.5, color=INK, weight='bold')
ax.legend([Patch(fc='#777777'), Patch(fc='#777777', alpha=0.45, hatch='///', ec='white')],
          ['trained keys', 'held-out keys'], frameon=False, fontsize=8, loc='upper right')
clean(ax)

L = np.arange(13)
for ax, t, title, lb in zip(axes[1:4], ('key', 'phase', 'after_I'),
                            ('Key pairs', 'Phase pairs', 'After-tonic-chord pairs'), 'bcd'):
    for m in MODELS:
        ax.plot(L, iia[m][t], color=MC[m], lw=2.0, marker='o', ms=3.2,
                markeredgecolor='white', markeredgewidth=0.6, ls='-' if m in FA else (0, (4, 2)))
    ax.set_title(f'{lb}   {title}', loc='left', fontsize=10.5, color=INK, weight='bold')
    ax.set_xlabel('Layer swapped (last step)')
    ax.set_xticks(range(0, 13, 2)); ax.set_xlim(-0.3, 12.3); ax.set_ylim(0, 0.6)
    clean(ax)
axes[1].set_ylabel("IIA: swapped run picks B's answer")

ax = axes[4]
cols = [('iia', 'no swap', 0.35), ('rule_cf', 'rule swap', 0.7), ('full_cf', 'full swap', 1.0)]
w = 0.26
for x, t in enumerate(('key', 'phase', 'after_I')):
    for k, m in enumerate(FA):
        q = p0[(p0.model == m) & (p0.t == t)]
        for j, (c, _, a) in enumerate(cols):
            xx = x + (k - 1) * w + (j - 1) * w * 0.3
            ax.bar(xx, q[c].mean(), w * 0.28, color=MC[m], alpha=a, zorder=2, lw=0)
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(['Key', 'Phase', 'After tonic'])
ax.set_ylim(0, 0.6); ax.set_ylabel("Picks B's answer")
ax.set_title("e   Rule swap: B's rule input only", loc='left', fontsize=10.5, color=INK,
             weight='bold')
ax.legend([Patch(fc='#555555', alpha=a) for _, _, a in cols], [l for _, l, _ in cols],
          frameon=False, fontsize=8, loc='upper right')
clean(ax)

fig.legend([Line2D([], [], color=MC[m], lw=2.2, ls='-' if m in FA else (0, (4, 2)))
            for m in MODELS] + [Line2D([], [], color='none')],
           [MLAB[m] for m in MODELS] + ['chance = 1/24 ≈ 0.04'],
           loc='upper center', ncol=6, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout()
out = sys.argv[2]
fig.savefig(out + '.png', dpi=200, facecolor='white', bbox_inches='tight')
fig.savefig(out + '.pdf', facecolor='white', bbox_inches='tight')
print('ok')
