"""X11 copy-free patching figure (run r4, --foreign, whole-bar readout).

Share of the full-swap effect carried by one hidden vector at the pre-downbeat
step, per layer: (IIA_L - no_swap) / (full_swap - no_swap). Numbers from the r4 log.

    python midi_adapter/plot_x11_patching.py OUT_PREFIX
"""
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

IIA = {  # model -> type -> IIA by layer 0..12 (all tonics)
    'base': {'key': [.06, .05, .05, .05, .06, .08, .09, .12, .21, .27, .33, .37, .40],
             'phase': [.14, .15, .16, .16, .17, .21, .27, .29, .34, .33, .33, .30, .34],
             'after_I': [.16, .16, .16, .17, .19, .24, .29, .34, .37, .38, .38, .36, .38]},
    'finetune': {'key': [.05, .06, .06, .06, .07, .09, .12, .14, .20, .23, .26, .31, .33],
                 'phase': [.07, .07, .07, .07, .08, .12, .16, .20, .21, .21, .21, .21, .26],
                 'after_I': [.08, .08, .08, .08, .09, .13, .17, .22, .24, .24, .23, .21, .23]},
    'random': {'key': [.04] * 13, 'phase': [.04] * 13, 'after_I': [.03] * 13},
}
FULL = {'base': {'key': .38, 'phase': .31, 'after_I': .35},
        'finetune': {'key': .31, 'phase': .25, 'after_I': .21},
        'random': {'key': .04, 'phase': .04, 'after_I': .03}}
NOSWAP = {  # unpatched A run picks B's answer (r4 pairs.csv, layer-0 rows, base_pred == cf)
    'base': {'key': .037, 'phase': .134, 'after_I': .148},
    'finetune': {'key': .037, 'phase': .059, 'after_I': .073},
    'random': {'key': .045, 'phase': .036, 'after_I': .030}}
BEH = {  # unpatched whole-bar accuracy, trained / held-out keys (r4)
    'base': {'any': (.36, .37), 'after_I': (.36, .39)},
    'finetune': {'any': (.26, .28), 'after_I': (.19, .21)},
    'random': {'any': (.04, .03), 'after_I': (.05, .01)}}
INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'
COL = {'key': '#257de0', 'after_I': '#2a9d8f', 'phase': '#8fcfc6'}
LAB = {'key': 'Key pairs', 'after_I': 'After-tonic pairs (phase)', 'phase': 'Phase pairs'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2})

fig, axes = plt.subplots(1, 3, figsize=(13, 4.0), gridspec_kw={'width_ratios': [1, 1, 0.75]})
L = list(range(13))
for ax, m, title in zip(axes[:2], ('base', 'finetune'), ('Pretrained base', 'Finetune baseline')):
    for t in ('phase', 'after_I', 'key'):
        y, f = IIA[m][t], FULL[m][t]
        b0 = NOSWAP[m][t]
        share = [(v - b0) / (f - b0) for v in y]
        ax.plot(L, share, color=COL[t], lw=2.2 if t != 'phase' else 1.4,
                ls='-' if t != 'phase' else '--', marker='o', ms=3.5,
                markeredgecolor='white', markeredgewidth=0.7, label=LAB[t])
    ax.axhline(1, color=INK2, lw=1, ls=':')
    ax.axhline(0, color=INK2, lw=0.8, ls=':')
    ax.text(12.2, 0.03, 'no swap = 0', fontsize=8, color=INK2, ha='right', va='bottom')
    ax.text(0.2, 1.03, 'full swap = 1', fontsize=8, color=INK2, ha='left', va='bottom')
    ax.set_title(title, loc='left', fontsize=11, color=INK)
    ax.set_xlabel('Layer patched (one vector, step before the next bar)')
    ax.set_xticks(range(0, 13, 2)); ax.set_xlim(-0.3, 12.3); ax.set_ylim(-0.1, 1.35)
    ax.grid(axis='y', color=GRID); ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel('Share of full-swap effect')
axes[1].legend(frameon=False, fontsize=8.5, loc='center left', bbox_to_anchor=(0.0, 0.55))

ax = axes[2]
groups = ['any', 'after_I']
xs = range(2); w = 0.26
for k, (m, c, lab) in enumerate((('base', '#257de0', 'Pretrained'), ('finetune', '#f47230', 'Finetune'),
                                 ('random', '#a3a3a3', 'Random init'))):
    for x, g in zip(xs, groups):
        tr, ho = BEH[m][g]
        xx = x + (k - 1) * w
        ax.bar(xx - w * 0.23, tr, w * 0.44, color=c, label=lab if g == 'any' else None, zorder=2)
        ax.bar(xx + w * 0.23, ho, w * 0.44, color=c, alpha=0.45, hatch='///', edgecolor='white', lw=0)
        ax.text(xx - w * 0.23, tr + 0.01, f'{tr:.2f}', ha='center', fontsize=6.3, color=INK, rotation=90, va='bottom')
        ax.text(xx + w * 0.23, ho + 0.01, f'{ho:.2f}', ha='center', fontsize=6.3, color=INK, rotation=90, va='bottom')
ax.set_xticks(list(xs)); ax.set_xticklabels(['Any bar', 'After tonic\nchord'])
ax.set_ylim(0, 0.6); ax.set_title('Behaviour: picks the rule chord', loc='left', fontsize=11, color=INK)
ax.axhline(1 / 24, color=INK2, lw=1, ls=':', label='chance 1/24')
from matplotlib.patches import Patch
h, l = ax.get_legend_handles_labels()
h += [Patch(fc='#888888'), Patch(fc='#888888', alpha=0.45, hatch='///', ec='white')]
l += ['trained keys', 'held-out keys']
ax.legend(h, l, frameon=False, fontsize=7.8, loc='upper right', ncol=2)
ax.grid(axis='y', color=GRID); ax.set_axisbelow(True)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
fig.tight_layout()
out = sys.argv[1]
fig.savefig(out + '.png', dpi=200, facecolor='white', bbox_inches='tight')
fig.savefig(out + '.pdf', facecolor='white', bbox_inches='tight')
print('ok')
