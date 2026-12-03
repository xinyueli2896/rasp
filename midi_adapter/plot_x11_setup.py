"""X11 setup schematic (behavioural test + patching/full swap).

    python midi_adapter/plot_x11_setup.py OUT_PREFIX   # writes OUT_PREFIX.png and .pdf
"""
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#d9d9d9'
CH = {'I': '#257de0', 'IV': '#2a9d8f', 'V': '#f47230'}
HL = '#d62f6b'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})

fig = plt.figure(figsize=(13, 11.6))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 130); ax.set_ylim(-30, 86); ax.axis('off')

def box(x, y, w, h, fc='white', ec=INK2, lw=1.2, r=0.8, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}',
                                fc=fc, ec=ec, lw=lw, **kw))
def text(x, y, s, **kw):
    kw.setdefault('ha', 'center'); kw.setdefault('va', 'center'); kw.setdefault('color', INK)
    ax.text(x, y, s, **kw)
def arrow(x0, y0, x1, y1, col=INK2, lw=1.4, style='-|>', ls='-', rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=12,
                                 color=col, lw=lw, ls=ls, connectionstyle=f'arc3,rad={rad}'))
def bars(x, y, names, funcs, w=6.2, h=5, label=None):
    for k, (n, f) in enumerate(zip(names, funcs)):
        box(x + k * (w + 0.6), y, w, h, fc=CH[f], ec=CH[f], alpha=0.9)
        text(x + k * (w + 0.6) + w / 2, y + h / 2 + 0.6, n, color='white', fontsize=12, weight='bold')
        text(x + k * (w + 0.6) + w / 2, y + h / 2 - 1.4, f, color='white', fontsize=7.5)
    if label:
        text(x + len(names) * (w + 0.6) / 2, y + h + 1.6, label, fontsize=9, color=INK2)
    return x + len(names) * (w + 0.6)

# ---------------- panel (a) ----------------
text(2, 83.5, 'a   Behavioural test: which of 24 next bars does the model expect?', ha='left',
     fontsize=13, weight='bold')
text(2, 80.2, 'Rule (C major): I – IV – V – I = C – F – G – C, repeating.   Context ends anywhere in the cycle; '
     'here G C C, so the rule says the next bar is F (IV).', ha='left', fontsize=9.5, color=INK2)

xe = bars(3, 63, ['G', 'C', 'C'], ['V', 'I', 'I'], label='Context: 3 bars of piece A')
box(xe + 0.2, 63, 6.2, 5, fc='white', ec=INK2, ls='--')
text(xe + 3.3, 65.5, '?', fontsize=14, color=INK2)
text(xe + 3.3, 60.6, 'bar 4', fontsize=8.5, color=INK2)

arrow(xe + 7.4, 65.5, 41, 65.5)
box(41, 58.5, 20, 14, fc='#f4f4f4')
text(51, 68.6, 'MIDI model', fontsize=11, weight='bold')
text(51, 65.3, 'frozen: pretrained /', fontsize=8.5, color=INK2)
text(51, 63.2, 'finetuned / random init', fontsize=8.5, color=INK2)
text(51, 60.6, 'scores each candidate bar', fontsize=8.5, color=INK2)

# candidate source
box(41, 41, 20, 11.5, fc='white', ec=INK2)
text(51, 49.6, "Candidate source", fontsize=9.5, weight='bold')
box(46.4, 42.6, 9.2, 4.6, fc=CH['V'], ec=CH['V'])
text(51, 44.9, 'G bar', color='white', weight='bold', fontsize=10)
text(51, 38.6, 'from a different piece C,\nchord = neither answer', fontsize=8, color=INK2)
arrow(61.3, 46.8, 67, 52, rad=-0.15)
text(70.5, 44.6, 're-voice into\nall 24 chords', fontsize=8, color=INK2, ha='left')

# candidate list
cands = [('C', '−41.9', None), ('C♯', '−97.3', None), ('D', '−60.2', None), ('…', '', None),
         ('F', '−38.4', 'rule'), ('…', '', None), ('G', '−40.0', 'unedited'), ('…', '', None),
         ('B♭m', '−88.1', None)]
cx, cy0 = 67, 74.5
text(cx + 11, cy0 + 2.4, '24 candidate bars  ·  log p(bar | context)', fontsize=9, color=INK2)
text(cx + 11, 49.5, '(scores illustrative)', fontsize=7.5, color=INK2)
for k, (n, sc, tag) in enumerate(cands):
    y = cy0 - 2.2 - k * 2.6
    if n == '…':
        text(cx + 3, y + 1, '⋮', fontsize=11, color=INK2); continue
    col = CH['IV'] if tag == 'rule' else (CH['V'] if tag == 'unedited' else '#ececec')
    box(cx, y, 6, 2.1, fc=col, ec=col, r=0.4)
    text(cx + 3, y + 1.05, n, fontsize=9, color='white' if tag else INK, weight='bold')
    text(cx + 13, y + 1.05, sc, fontsize=9, color=INK, family='DejaVu Sans Mono')
    if tag == 'rule':
        text(cx + 17.5, y + 1.05, '← highest: pick', fontsize=8.5, color=CH['IV'], ha='left', weight='bold')
    if tag == 'unedited':
        text(cx + 17.5, y + 1.05, '(the source bar itself)', fontsize=8, color=INK2, ha='left')
arrow(61.3, 65.5, 66.5, 65.5)

box(98, 58, 30, 15, fc='#f7fbff', ec=CH['I'])
text(113, 69.8, 'Score', fontsize=10.5, weight='bold')
text(113, 65.6, 'pick = highest-scoring candidate', fontsize=8.7)
text(113, 62.9, 'correct if pick = rule chord (F)', fontsize=8.7)
text(113, 60.2, 'accuracy over contexts; chance = 1/24', fontsize=8.7, color=INK2)
text(113, 51, 'Subset "after I": context ends on I,\n'
     'e.g. F G C → C  vs  G C C → F.\nLast chord identical, so only cycle\nposition gives the answer.',
     fontsize=8.5, color=INK2)

# divider
ax.plot([2, 128], [33.5, 33.5], color=GRID, lw=1)

# ---------------- panel (b) ----------------
text(2, 30.6, 'b   Intervention: interchange (activation) patching and full swap', ha='left',
     fontsize=13, weight='bold')

def grid(x0, y0, names, funcs, title, hl_layer=None, col_hl=HL, cell=1.05, rowh=0.95):
    # columns: 3 bars x 4 shown steps + last pre-downbeat step
    ncol = 13; nrow = 13
    for j in range(ncol):
        for i in range(nrow):
            last = j == ncol - 1
            fc = '#f2f2f2' if not last else '#e4e4e4'
            if hl_layer is not None and last and i == hl_layer:
                fc = col_hl
            ax.add_patch(Rectangle((x0 + j * cell, y0 + i * rowh), cell * 0.92, rowh * 0.86,
                                   fc=fc, ec='none'))
    for k, (n, f) in enumerate(zip(names, funcs)):
        bx = x0 + k * 4 * cell
        ax.add_patch(Rectangle((bx, y0 - 2.4), 4 * cell - 0.15, 1.9, fc=CH[f], ec='none'))
        text(bx + 2 * cell, y0 - 1.45, n, color='white', fontsize=8.5, weight='bold')
    text(x0 + ncol * cell / 2, y0 + nrow * rowh + 1.3, title, fontsize=9, color=INK)
    text(x0 - 1.0, y0 + 0.4, '0', fontsize=7, color=INK2)
    text(x0 - 1.4, y0 + 12 * rowh + 0.4, '12', fontsize=7, color=INK2)
    text(x0 - 3.2, y0 + 6 * rowh, 'layer', fontsize=7.5, color=INK2, rotation=90)
    return x0 + (ncol - 1) * cell + cell * 0.46, y0, rowh

L = 8
gx_s, gy_s, rh = grid(6, 6.2, ['F', 'G', 'C'], ['IV', 'V', 'I'],
                      'Partner context B (other piece)\nrule answer: C', hl_layer=L)
gx_b, gy_b, _ = grid(32, 6.2, ['G', 'C', 'C'], ['V', 'I', 'I'],
                     'Original context A\nrule answer: F', hl_layer=L)
arrow(gx_s + 0.6, gy_s + L * rh + 0.4, gx_b - 0.2, gy_b + L * rh + 0.4, col=HL, lw=2, rad=-0.2)
text(25.5, 24.4, 'copy ONE vector (layer L, last context step)', fontsize=8.4, color=HL)
text(38.5, 1.8, 'last column = step just before bar 4', fontsize=7.5, color=INK2)

arrow(47, 10, 53, 10)
box(53.5, 5, 18, 10, fc='white')
text(62.5, 12.4, 'score the same', fontsize=8.8)
text(62.5, 10.2, '24 candidates', fontsize=8.8)
text(62.5, 7.6, '(edited G bar)', fontsize=8, color=INK2)
arrow(71.8, 10, 76, 10)
box(76.5, 4.2, 20, 15.5, fc='#fff5f8', ec=HL)
text(86.5, 16.6, 'IIA at layer L', fontsize=10, weight='bold', color=HL)
text(86.5, 13.2, '= share of pairs where', fontsize=8.5)
text(86.5, 11.0, 'the pick switches to', fontsize=8.5)
text(86.5, 8.8, "B's answer (C)", fontsize=8.5)
text(86.5, 5.9, 'repeat for L = 0 … 12', fontsize=8, color=INK2)

box(100, 4.2, 28, 22.5, fc='#f7f7f7', ec=INK2)
text(114, 23.8, 'Full swap (control / ceiling)', fontsize=10, weight='bold')
text(114, 20.0, 'feed ALL of context B,', fontsize=8.6)
text(114, 17.8, 'score the same 24 candidates', fontsize=8.6)
text(114, 14.2, "→ B's answer: context is used", fontsize=8.6, color=CH['IV'])
text(114, 11.9, "→ A's answer: candidate preferred", fontsize=8.6, color=CH['V'])
text(114, 9.8, '   regardless of context', fontsize=8.6, color=CH['V'])
text(114, 6.4, 'No one-vector patch can move\nthe pick more than this.', fontsize=8, color=INK2)

ax.plot([2, 128], [-1.5, -1.5], color=GRID, lw=1)
text(2, -4.5, 'c   Pair types (A in C major).  Candidates re-voice a bar from a third piece whose chord is '
     'neither answer.', ha='left', fontsize=13, weight='bold')

def mini(x, y, names, funcs, ans, ans_f, w=3.6, h=3.2):
    for k, (n, f) in enumerate(zip(names, funcs)):
        box(x + k * (w + 0.4), y, w, h, fc=CH[f], ec=CH[f], r=0.4)
        text(x + k * (w + 0.4) + w / 2, y + h / 2, n, color='white', fontsize=9.5, weight='bold')
    xa = x + 3 * (w + 0.4)
    text(xa + 1.4, y + h / 2, '→', fontsize=11, color=INK2)
    box(xa + 2.8, y, w, h, fc='white', ec=CH[ans_f], lw=1.8, r=0.4)
    text(xa + 2.8 + w / 2, y + h / 2, ans, color=CH[ans_f], fontsize=9.5, weight='bold')

cards = [
    ('Key pair', 'tests: is the key used?',
     ('C', 'F', 'G'), ('I', 'IV', 'V'), 'C', 'I',
     ('D', 'G', 'A'), ('I', 'IV', 'V'), 'D', 'I',
     'B = A transposed (here +2).\nSame cycle position, different key.', 'F bar'),
    ('Phase pair', 'tests: is cycle position used?',
     ('C', 'C', 'F'), ('I', 'I', 'IV'), 'G', 'V',
     ('F', 'G', 'C'), ('IV', 'V', 'I'), 'C', 'I',
     'B from ANOTHER piece in the same key,\nwith a different next chord.', 'F bar'),
    ('After-I pair', 'the hard case: same last chord',
     ('G', 'C', 'C'), ('V', 'I', 'I'), 'F', 'IV',
     ('F', 'G', 'C'), ('IV', 'V', 'I'), 'C', 'I',
     'Both end on I; only knowing the cycle\nposition separates "→ IV" from "→ I".', 'G bar'),
]
for k, (title, sub, a, af, aa, aaf, b, bf, bb, bbf, note, cand) in enumerate(cards):
    x0 = 3 + k * 42.5
    box(x0, -29, 40, 21.5, fc='#fafafa', ec=GRID)
    text(x0 + 2, -9.9, title, ha='left', fontsize=11, weight='bold')
    text(x0 + 38, -9.9, sub, ha='right', fontsize=8.5, color=INK2)
    text(x0 + 2, -14.2, 'A', ha='left', fontsize=9.5, weight='bold')
    mini(x0 + 5, -15.8, a, af, aa, aaf)
    text(x0 + 2, -19.2, 'B', ha='left', fontsize=9.5, weight='bold')
    mini(x0 + 5, -20.8, b, bf, bb, bbf)
    text(x0 + 30.5, -14.2, 'rule answer', fontsize=7.5, color=INK2, ha='left')
    text(x0 + 30.5, -19.2, "B's answer", fontsize=7.5, color=INK2, ha='left')
    text(x0 + 2, -25.0, note, ha='left', fontsize=8.2, color=INK2, va='center')
    text(x0 + 38, -27.3, 'candidates: ' + cand, ha='right', fontsize=8.2, color=INK)

out = sys.argv[1]
fig.savefig(out + '.png', dpi=200, facecolor='white')
fig.savefig(out + '.pdf', facecolor='white')
print('ok')
