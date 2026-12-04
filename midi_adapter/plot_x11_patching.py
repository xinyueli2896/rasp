"""X11 copy-free patching figure (run r4, --foreign, whole-bar readout).

a: behaviour (rule-chord pick accuracy). b-d: raw IIA per layer when one hidden
vector at the pre-downbeat step is swapped from B. Numbers from the r4 log.

    python midi_adapter/plot_x11_patching.py OUT_PREFIX
"""
import sys
import matplotlib
LA, LB = (sys.argv[2] if len(sys.argv) > 2 else 'ab')  # panel letters, e.g. 'de' in the combined figure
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
IIA_SPLIT = {  # (trained, held-out) IIA by layer, from r4 summary.csv (part column)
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
                             [.10, .11, .11, .11, .12, .16, .19, .25, .26, .27, .25, .23, .27])},
    'random': {'key': ([.05] * 13, [.03] * 13), 'phase': ([.04] * 13, [.02] * 13),
               'after_I': ([.04] * 13, [.01] * 13)},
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
ax.set_ylim(0, 0.45); ax.set_ylabel('Picks the rule chord (of 24)')
ax.set_title('Rule-chord picks', loc='left', fontsize=10.5, color=INK)
from matplotlib.lines import Line2D
h = [Patch(fc='#777777'), Patch(fc='#777777', alpha=0.45, hatch='///', ec='white'),
     Line2D([], [], color='none')]
ax.legend(h[:2], ['trained keys', 'held-out keys'], frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.09), ncol=2)
clean(ax)

# b-d) raw IIA, one panel per pair type, one line per model
L = list(range(13))
for ax, t, title in zip(axes[1:], ('key', 'phase', 'after_I'),
                        ('Key pairs', 'Phase pairs', 'After-tonic-chord pairs')):
    for m in ('base', 'finetune'):  # random init hidden in b (flat at chance)
        tr, ho = IIA_SPLIT[m][t]
        ax.plot(L, tr, color=MC[m], lw=2.2 if m != 'random' else 1.6, marker='o', ms=3.5,
                markeredgecolor='white', markeredgewidth=0.7, label=MLAB[m])
        ax.plot(L, ho, color=MC[m], lw=1.6, alpha=0.5, marker='o', ms=3.5, mfc='white',
                markeredgecolor=MC[m], markeredgewidth=0.9)
        # offset dash phases so equal no-swap lines (key pairs: both .037) alternate colours
        ax.axhline(NOSWAP[m][t], color=MC[m], lw=1.3, ls=(0 if m == 'base' else 4, (4, 4)), alpha=0.9)
    ax.set_title(title, loc='left', fontsize=10.5, color=INK)
    ax.set_xlabel('Layer swapped (last step)')
    ax.set_xticks(range(0, 13, 2)); ax.set_xlim(-0.3, 12.3); ax.set_ylim(0, 0.45)
    clean(ax)
axes[1].set_ylabel("IIA: swapped run picks B's answer")

# one shared model legend for the whole figure
from matplotlib.lines import Line2D
LEG = ([Patch(fc=MC[m]) for m in ('base', 'finetune', 'random')] + [Line2D([], [], color='none')],
       [MLAB[m] for m in ('base', 'finetune', 'random')] + ['chance = 1/24 ≈ 0.04'])
# line styles of the intervention panels, explained once inside the first one
axes[1].legend([Line2D([], [], color='black', lw=2, marker='o', ms=4),
                Line2D([], [], color='black', lw=1.6, alpha=0.5, marker='o', ms=4, mfc='white',
                       markeredgecolor='black'),
                Line2D([], [], color='black', lw=1.3, ls=(0, (4, 4)))],
               ['swapped, trained keys', 'swapped, held-out keys', 'no swap'],
               loc='upper left', frameon=False, fontsize=8)
fig.tight_layout()
# group header over the three intervention panels
fig.canvas.draw()
b1, b3 = axes[1].get_position(), axes[3].get_position()
ytop = b1.y1 + 0.075
fig.text(b1.x0, ytop + 0.012, f'{LB}   Intervention results: swap B\'s last-step vector into A at one layer',
         fontsize=11, weight='bold', color=INK, ha='left', va='bottom')
fig.add_artist(plt.Line2D([b1.x0, b3.x1], [ytop, ytop], color=INK2, lw=1, transform=fig.transFigure))
a0 = axes[0].get_position()
fig.text(a0.x0, ytop + 0.012, f'{LA}   Behavioural test results', fontsize=11, weight='bold', color=INK,
         ha='left', va='bottom')
fig.add_artist(plt.Line2D([a0.x0, a0.x1], [ytop, ytop], color=INK2, lw=1, transform=fig.transFigure))
fig.legend(*LEG, loc='upper center', ncol=4, frameon=False, fontsize=9.5,
           bbox_to_anchor=(0.5, -0.02), bbox_transform=fig.transFigure)
out = sys.argv[1]
fig.savefig(out + '.png', dpi=200, facecolor='white', bbox_inches='tight')
fig.savefig(out + '.pdf', facecolor='white', bbox_inches='tight')
print('ok')
