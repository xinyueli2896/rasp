"""X11 copy-free patching figure (run r4, --foreign, whole-bar readout).

Share of the full-swap effect carried by one hidden vector at the pre-downbeat
step, per layer: (IIA_L - no_swap) / (full_swap - no_swap). Numbers from the r4 log.

    python midi_adapter/plot_x11_patching.py OUT_PREFIX
"""
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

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
# one colour per MODEL everywhere in the figure
MC = {'base': '#257de0', 'finetune': '#f47230', 'random': '#a3a3a3'}
MLAB = {'base': 'Pretrained base', 'finetune': 'Finetune baseline', 'random': 'Random init'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2})

def clean(ax):
    ax.grid(axis='y', color=GRID); ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)

fig, axes = plt.subplots(1, 4, figsize=(15, 4.1), gridspec_kw={'width_ratios': [1.05, 1, 1, 1]})

# a) behaviour
ax = axes[0]
groups = ['any', 'after_I']
w = 0.26
for k, m in enumerate(('base', 'finetune', 'random')):
    for x, g in enumerate(groups):
        tr, ho = BEH[m][g]
        xx = x + (k - 1) * w
        ax.bar(xx - w * 0.23, tr, w * 0.44, color=MC[m], zorder=2)
        ax.bar(xx + w * 0.23, ho, w * 0.44, color=MC[m], alpha=0.45, hatch='///', edgecolor='white',
               lw=0, zorder=2)
        for dx, v in ((-w * 0.23, tr), (w * 0.23, ho)):
            ax.text(xx + dx, v + 0.01, f'{v:.2f}', ha='center', va='bottom', fontsize=6.3,
                    color=INK, rotation=90)
ax.set_xticks([0, 1]); ax.set_xticklabels(['Any bar', 'After tonic chord'])
ax.set_ylim(0, 0.6); ax.set_ylabel('Picks the rule chord (of 24)')
ax.axhline(1 / 24, color=INK2, lw=1, ls=':', zorder=1)
ax.set_title('a   Behaviour', loc='left', fontsize=11, color=INK, weight='bold')
from matplotlib.lines import Line2D
h = [Patch(fc='#777777'), Patch(fc='#777777', alpha=0.45, hatch='///', ec='white'),
     Line2D([], [], color=INK2, lw=1, ls=':')]
ax.legend(h, ['trained keys', 'held-out keys', 'chance (1/24)'], frameon=False, fontsize=8, loc='upper right')
clean(ax)

# b-d) patching share, one panel per pair type, one line per model
L = list(range(13))
for ax, t, title in zip(axes[1:], ('key', 'phase', 'after_I'),
                        ('b   Key pairs', 'c   Phase pairs', 'd   After-tonic-chord pairs')):
    for m in ('base', 'finetune'):
        y, f, b0 = IIA[m][t], FULL[m][t], NOSWAP[m][t]
        ax.plot(L, [(v - b0) / (f - b0) for v in y], color=MC[m], lw=2.2, marker='o', ms=3.5,
                markeredgecolor='white', markeredgewidth=0.7, label=MLAB[m])
    ax.axhline(1, color=INK2, lw=1, ls=':'); ax.axhline(0, color=INK2, lw=0.8, ls=':')
    ax.text(0.1, 1.03, 'full swap = 1', fontsize=7.5, color=INK2, ha='left', va='bottom')
    ax.text(12.2, -0.04, 'no swap = 0', fontsize=7.5, color=INK2, ha='right', va='top')
    ax.set_title(title, loc='left', fontsize=11, color=INK, weight='bold')
    ax.set_xlabel('Layer swapped (last step)')
    ax.set_xticks(range(0, 13, 2)); ax.set_xlim(-0.3, 12.3); ax.set_ylim(-0.15, 1.35)
    clean(ax)
axes[1].set_ylabel('Share of full-swap effect')

# one shared model legend for the whole figure
fig.legend([Patch(fc=MC[m]) for m in ('base', 'finetune', 'random')],
           [MLAB[m] for m in ('base', 'finetune', 'random')], loc='upper center', ncol=3,
           frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 1.07))
fig.text(0.99, -0.02, 'Random init not shown in b–d: its full swap equals chance, so the share is undefined.',
         ha='right', fontsize=7.5, color=INK2)
fig.tight_layout()
out = sys.argv[1]
fig.savefig(out + '.png', dpi=200, facecolor='white', bbox_inches='tight')
fig.savefig(out + '.pdf', facecolor='white', bbox_inches='tight')
print('ok')
