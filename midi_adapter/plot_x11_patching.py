"""X11 copy-free patching figure (run r4, --foreign, whole-bar readout).

Share of the full-swap effect carried by one hidden vector at the pre-downbeat
step, per layer: (IIA_L - IIA_0) / (full_swap - IIA_0). Numbers from the r4 log.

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
INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'
COL = {'key': '#257de0', 'after_I': '#2a9d8f', 'phase': '#8fcfc6'}
LAB = {'key': 'Key pairs', 'after_I': 'After-I pairs (phase)', 'phase': 'Phase pairs'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2})

fig, axes = plt.subplots(1, 3, figsize=(13, 4.0), gridspec_kw={'width_ratios': [1, 1, 0.75]})
L = list(range(13))
for ax, m, title in zip(axes[:2], ('base', 'finetune'), ('Pretrained base', 'Finetune baseline')):
    for t in ('phase', 'after_I', 'key'):
        y, f = IIA[m][t], FULL[m][t]
        share = [(v - y[0]) / (f - y[0]) for v in y]
        ax.plot(L, share, color=COL[t], lw=2.2 if t != 'phase' else 1.4,
                ls='-' if t != 'phase' else '--', marker='o', ms=3.5,
                markeredgecolor='white', markeredgewidth=0.7, label=LAB[t])
    ax.axhline(1, color=INK2, lw=1, ls=':')
    ax.text(0.2, 1.03, 'full swap = 1', fontsize=8, color=INK2, ha='left', va='bottom')
    ax.set_title(title, loc='left', fontsize=11, color=INK)
    ax.set_xlabel('Layer patched (one vector, step before the next bar)')
    ax.set_xticks(range(0, 13, 2)); ax.set_xlim(-0.3, 12.3); ax.set_ylim(-0.1, 1.35)
    ax.grid(axis='y', color=GRID); ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel('Share of full-swap effect')
axes[1].legend(frameon=False, fontsize=8.5, loc='lower right')

ax = axes[2]
types = ['key', 'phase', 'after_I']
xs = range(3); w = 0.26
for k, (m, c, lab) in enumerate((('base', '#257de0', 'Pretrained'), ('finetune', '#f47230', 'Finetune'),
                                 ('random', '#a3a3a3', 'Random init'))):
    vals = [FULL[m][t] for t in types]
    ax.bar([x + (k - 1) * w for x in xs], vals, w * 0.92, color=c, label=lab)
    for x, v in zip(xs, vals):
        ax.text(x + (k - 1) * w, v + 0.01, f'{v:.2f}', ha='center', fontsize=7.5, color=INK)
ax.set_xticks(list(xs)); ax.set_xticklabels(['Key', 'Phase', 'After I'])
ax.set_ylim(0, 0.5); ax.set_title('Full swap: picks B\'s rule chord', loc='left', fontsize=11, color=INK)
ax.axhline(1 / 24, color=INK2, lw=1, ls=':'); ax.text(-0.45, 1 / 24 + 0.008, 'chance', fontsize=7.5, color=INK2, ha='left')
ax.legend(frameon=False, fontsize=8.5, loc='upper left')
ax.grid(axis='y', color=GRID); ax.set_axisbelow(True)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
fig.tight_layout()
out = sys.argv[1]
fig.savefig(out + '.png', dpi=200, facecolor='white', bbox_inches='tight')
fig.savefig(out + '.pdf', facecolor='white', bbox_inches='tight')
print('ok')
