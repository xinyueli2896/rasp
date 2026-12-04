"""X11 setup figure, v2 (xinyue's outline): a concept, b behavioural test, c intervention.

    python midi_adapter/plot_x11_setup_v2.py OUT_PREFIX   # OUT_PREFIX.png / .pdf
"""
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#d9d9d9'
CH = {'I': '#257de0', 'IV': '#2a9d8f', 'V': '#f47230'}
HL = '#d62f6b'
# one colour per chord NAME, so the same chord looks the same everywhere
NAME_COL = {'C': '#257de0', 'F': '#2a9d8f', 'G': '#f47230', 'D': '#8e6bd1', 'A': '#b8860b'}
def ccol(n, f):
    return NAME_COL.get(n, CH.get(f, '#888888'))
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
fig = plt.figure(figsize=(13, 12.95))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 130); ax.set_ylim(-20, 111.5); ax.axis('off')

def box(x, y, w, h, fc='white', ec=INK2, lw=1.2, r=0.6, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}',
                                fc=fc, ec=ec, lw=lw, **kw))
def text(x, y, s, **kw):
    kw.setdefault('ha', 'center'); kw.setdefault('va', 'center'); kw.setdefault('color', INK)
    ax.text(x, y, s, **kw)
def arrow(x0, y0, x1, y1, col=INK2, lw=1.3, rad=0.0, ms=11):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=ms,
                                 color=col, lw=lw, connectionstyle=f'arc3,rad={rad}'))
def chord(x, y, n, f, w=5, h=4, sub=True, fs=11):
    c = ccol(n, f)
    box(x, y, w, h, fc=c, ec=c, r=0.45)
    text(x + w / 2, y + h / 2 + (0.5 if sub else 0), n, color='white', fontsize=fs, weight='bold')
    if sub:
        text(x + w / 2, y + 1.0, f, color='white', fontsize=7)
def seq(x, y, items, w=5, h=4, gap=0.5, **kw):
    for k, (n, f) in enumerate(items):
        chord(x + k * (w + gap), y, n, f, w, h, **kw)
    return x + len(items) * (w + gap)
def qbox(x, y, w=5, h=4, label='?', col=INK2):
    box(x, y, w, h, fc='white', ec=col, ls='--', r=0.45)
    text(x + w / 2, y + h / 2, label, fontsize=12, color=col, weight='bold')
def sep(y):
    ax.plot([2, 128], [y, y], color=GRID, lw=1)

# ---------------- a: concept (compact) ----------------
text(2, 109, 'a   The cadence rule = key + phase', ha='left', fontsize=13, weight='bold')
text(2, 105.9, 'next chord = CADENCE[key][phase]: in C major the cycle I – IV – V – I repeats every 4 bars',
     ha='left', fontsize=9.5, color=INK2)
items = [('C', 'I'), ('F', 'IV'), ('G', 'V'), ('C', 'I'), ('C', 'I'), ('F', 'IV')]
x0, st = 14, 6.4
text(12, 101.3, 'chords', fontsize=9.5, ha='right', color=INK2)
seq(x0, 99.6, items, w=5.6, h=3.4, gap=0.8, sub=False, fs=11)
text(x0 + 6 * st + 1.5, 101.3, '…', fontsize=13, color=INK2)
text(12, 97.1, 'phase', fontsize=9.5, ha='right', color=INK2)
for k in range(6):
    text(x0 + k * st + 2.8, 97.1, str(k % 4), fontsize=10.5, weight='bold')
text(12, 93.8, 'key', fontsize=9.5, ha='right', color=INK2)
box(x0, 92.6, 6 * st - 0.8, 2.4, fc='#eef4fc', ec=CH['I'], r=0.4)
text(x0 + 3 * st - 0.4, 93.8, 'C major (same for every bar)', fontsize=8.8, color=CH['I'])
box(62, 92.6, 65.5, 10.4, fc='#fafafa', ec=GRID)
text(94.75, 100.7, 'To predict the next chord, a model needs the KEY (which I, IV, V)', fontsize=9.2)
text(94.75, 97.8, 'and the PHASE (where in the cycle).', fontsize=9.2, color=CH['IV'], weight='bold')
text(94.75, 94.8, 'Same last chord C: after phase 3 → C, after phase 0 → F', fontsize=8.5, color=INK2)
sep(91.5)

# ---------------- b: behavioural test ----------------
text(2, 88.5, 'b   Behavioural test: which of 24 versions of one bar does the model find most likely next?',
     ha='left', fontsize=13, weight='bold')

def behaviour(y, label, ctx, ans, ans_f, probs, note):
    text(2, y + 14.5, label, ha='left', fontsize=10.5, weight='bold')
    text(4, y + 11.2, 'given (piece A)', ha='left', fontsize=9, color=INK2)
    xe = seq(4, y + 6, ctx)
    qbox(xe, y + 6)
    ax.plot([4, xe - 0.5], [y + 5.2, y + 5.2], color=INK2, lw=1)
    text(4, y + 1.5, 'choose a', ha='left', fontsize=9, color=INK2)
    chord(14, y - 0.5, 'G', 'V', w=6, h=4)
    text(17, y - 2.6, 'bar from piece B', fontsize=8.5, color=INK2)
    text(17, y - 4.6, '(chord ≠ the answer)', fontsize=7.8, color=INK2)
    # model
    arrow(xe + 5.8, y + 8, 42, y + 8)
    box(42, y + 3.5, 15, 9, fc='#f4f4f4')
    text(49.5, y + 9.4, 'MIDI model', fontsize=10, weight='bold')
    text(49.5, y + 6.4, 'scores each version', fontsize=8, color=INK2)
    arrow(21, y + 1.5, 28.5, y + 1.5)
    box(28.8, y - 1.2, 10, 5.4, fc='white', ec=INK2)
    text(33.8, y + 1.5, 're-voice into\n24 chords', fontsize=7.8)
    arrow(38.9, y + 1.5, 49.5, y + 3.3, rad=0.2)
    # fan of candidates
    arrow(57.2, y + 8, 63, y + 8)
    names = probs
    ys = [y + 14 - k * 2.85 for k in range(len(names))]
    for (n, f, p, tag), yy in zip(names, ys):
        if n == '⋮':
            text(66, yy + 1, '⋮', fontsize=11, color=INK2); continue
        ax.plot([63.3, 63.8], [y + 8, yy + 1.1], color=GRID, lw=0.8)
        col = ccol(n, f) if tag else '#ececec'
        box(64, yy, 5, 2.2, fc=col, ec=col, r=0.3)
        text(66.5, yy + 1.1, n, fontsize=8.8, weight='bold', color='white' if tag else INK)
        text(73.5, yy + 1.1, p, fontsize=9, family='DejaVu Sans Mono',
             weight='bold' if tag == 'ans' else 'normal')
        if tag == 'ans':
            text(77, yy + 1.1, '✓ highest = the rule chord', fontsize=8.6, color=ccol(n, f), ha='left',
                 weight='bold')
        if tag == 'src':
            text(77, yy + 1.1, '(the unedited G bar)', fontsize=8, color=INK2, ha='left')
    box(100, y - 0.5, 27.5, 14, fc='#fafafa', ec=GRID)
    for k, line in enumerate(note):
        text(113.75, y + 11 - k * 2.6, line, fontsize=8.5 if not line.startswith('(') else 7.8,
             color=INK2 if line.startswith('(') else INK)

behaviour(68, 'Any bar  (context ends anywhere in the cycle), e.g.  C F G → ?   (answer C)', [('C', 'I'), ('F', 'IV'), ('G', 'V')], 'C', 'I',
          [('C', 'I', '0.31', 'ans'), ('C♯', 'I', '0.01', None), ('D', 'I', '0.03', None),
           ('⋮', None, '', None), ('F', 'IV', '0.14', None), ('G', 'V', '0.22', 'src'),
           ('⋮', None, '', None)],
          ['Given the context, can the', 'model pick the correct next', 'chord out of 24 chords?', '(12 roots × major/minor; chance 1/24)'])
behaviour(44, 'After I  (context ends on the tonic), e.g.  G C C → ?   (answer F)',
          [('G', 'V'), ('C', 'I'), ('C', 'I')], 'F', 'IV',
          [('C', 'I', '0.20', None), ('C♯', 'I', '0.01', None), ('D', 'I', '0.02', None),
           ('⋮', None, '', None), ('F', 'IV', '0.28', 'ans'), ('G', 'V', '0.19', 'src'),
           ('⋮', None, '', None)],
          ['The model must understand the', 'PHASE, not just recall which bar', 'follows the previous one:',
           'C can go to either C or F.', '(probabilities illustrative)'])
sep(37)

# ---------------- c: intervention ----------------
text(2, 33.5, 'c   Intervention: run A, but swap in B\'s hidden state at the LAST step, one layer at a time',
     ha='left', fontsize=13, weight='bold')

def grid(x0, y0, cell=0.95, rowh=0.72, hl=None):
    for j in range(13):
        for i in range(13):
            last = j == 12
            fc = (HL if (last and i == hl) else ('#e2e2e2' if last else '#f1f1f1'))
            ax.add_patch(Rectangle((x0 + j * cell, y0 + i * rowh), cell * 0.9, rowh * 0.82,
                                   fc=fc, ec='none'))
    ax.add_patch(Rectangle((x0 + 12 * cell - 0.25, y0 - 0.25), cell * 0.9 + 0.5, 13 * rowh + 0.4,
                           fc='none', ec=HL, lw=1.1, ls='--'))
    return x0 + 12 * cell + cell * 0.45, y0

def intervention(x, title, sub, a_items, a_ans, b_items, b_ans, b_note):
    box(x, 1.5, 61.5, 29, fc='#fcfcfc', ec=GRID)
    text(x + 2, 28, title, ha='left', fontsize=11, weight='bold')
    text(x + 14, 28, sub, ha='left', fontsize=8.5, color=INK2)
    # B
    text(x + 2, 24.2, 'B', ha='left', fontsize=10, weight='bold')
    xe = seq(x + 5, 22.4, b_items, w=4, h=3.4, gap=0.4, sub=False, fs=9.5)
    text(xe + 2.8, 24.1, f'→ {b_ans}', fontsize=9.5, ha='left', weight='bold')
    text(x + 5, 20.6, b_note, ha='left', fontsize=7.8, color=INK2)
    gx, gy = grid(x + 33, 19.5, hl=8)
    # A
    text(x + 2, 12.2, 'A', ha='left', fontsize=10, weight='bold')
    xe = seq(x + 5, 10.4, a_items, w=4, h=3.4, gap=0.4, sub=False, fs=9.5)
    text(xe + 2.8, 12.1, f'→ {a_ans}', fontsize=9.5, ha='left', weight='bold')
    text(x + 5, 8.6, 'piece A (original run)', ha='left', fontsize=7.8, color=INK2)
    gx2, gy2 = grid(x + 33, 7.5, hl=8)
    for yy in (19.5, 7.5):
        text(x + 32.6, yy + 8 * 0.72 + 0.3, 'layer L →', fontsize=7.2, color=HL, ha='right')
    arrow(gx + 0.6, 19.5 + 8 * 0.72 + 0.3, gx2 + 0.6, 7.5 + 8 * 0.72 + 0.4, col=HL, lw=1.8, rad=-0.35)
    text(x + 49, 24.5, 'hidden states\n(layers × steps)', fontsize=7.3, color=INK2, ha='left')
    text(x + 49.5, 17.4, "copy the LAST step's\nvector at layer L", fontsize=7.6, color=HL, ha='left')
    text(x + 33 + 6, 5.6, 'dashed = last step (before bar 4); swapped one layer at a time, L = 0…12',
         fontsize=7.3, color=HL)
    text(x + 49.5, 10.5, 'patched\nA run', fontsize=8, color=HL, ha='left')
    text(x + 2, 3.4, f'IIA = share of pairs where the patched A run now picks {b_ans} (B\'s answer).  '
         'Full swap: see below.', ha='left', fontsize=7.8, color=INK)

intervention(3, 'Key pair', 'B differs in KEY only',
             [('C', 'I'), ('F', 'IV'), ('G', 'V')], 'C',
             [('D', 'I'), ('G', 'IV'), ('A', 'V')], 'D', 'B = A transposed up 2 (D major), same phase')
intervention(66, 'Phase pair', 'B differs in PHASE only',
             [('G', 'V'), ('C', 'I'), ('C', 'I')], 'F',
             [('F', 'IV'), ('G', 'V'), ('C', 'I')], 'C', 'another piece, same key (C major)')

# per-layer swap vs full swap, side by side
def mini_grid(x0, y0, mode, cell=0.62, rowh=0.5):
    for j in range(13):
        for i in range(13):
            on = (mode == 'full') or (j == 12 and i == 8)
            ax.add_patch(Rectangle((x0 + j * cell, y0 + i * rowh), cell * 0.88, rowh * 0.8,
                                   fc=HL if on else '#ececec', ec='none'))
    if mode != 'full':
        text(x0 - 0.4, y0 + 8 * rowh + 0.2, 'L', fontsize=7, color=HL, ha='right')
    text(x0 + 6.5 * cell, y0 - 0.9, 'steps →', fontsize=7, color=INK2)
    text(x0 - 0.4, y0 + 13 * rowh - 0.6, 'layers ↑', fontsize=7, color=INK2, ha='right')

box(3, -9.2, 124.5, 9.0, fc='#fcfcfc', ec=GRID)
mini_grid(12, -7.0, 'one')
text(22.5, -1.6, 'Per-layer swap (the curves)', ha='left', fontsize=9.5, weight='bold', color=HL)
text(22.5, -4.9, "Copy ONE vector from B: the last step at layer L.\nRepeat for L = 0, 1, …, 12; one A run per layer.\nCurves = share of full swap: (IIA_L − IIA_0) / (full − IIA_0).",
     ha='left', va='center', fontsize=8.2, color=INK)
mini_grid(75, -7.0, 'full')
text(85.5, -1.6, 'Full swap (the ceiling)', ha='left', fontsize=9.5, weight='bold', color=HL)
text(85.5, -4.9, "Replace ALL hidden states: every step, every layer.\n= just run B, scored on the same 24 candidates.\n(the behavioural test on B)",
     ha='left', va='center', fontsize=8.2, color=INK)


box(3, -19, 124.5, 7, fc='#fff5f8', ec=HL, lw=1.2)
text(65.25, -14.3, 'Why swap instead of optimise?  Swapping only uses a vector the model itself produced on a real input (B).',
     fontsize=9.5, color=INK)
text(65.25, -17.0, "If that natural vector changes the choice to B's answer, the information really present in that state "
     'is causally used by the model.', fontsize=9.5, color=INK)

out = sys.argv[1]
fig.savefig(out + '.png', dpi=200, facecolor='white')
fig.savefig(out + '.pdf', facecolor='white')
print('ok')
