"""
A maqam seyir as a compiled rule: the Arabic counterpart of I-IV-V-I.

Maqam music has no functional harmony, so there is no chord cycle to compile.
What carries the "home -> away -> home" function of I-IV-V-I is the seyir, the
melodic path of the maqam:

    phase 0  establish   lower jins on the tonic (qarar)     focus: tonic
    phase 1  ascend      lower jins, reaching the ghammaz    focus: ghammaz
    phase 2  pivot       upper jins on the ghammaz           focus: ghammaz
    phase 3  qafla       lower jins, descending to close     focus: tonic

A jins (a 3-5 note pitch collection on a root) plays the role of a chord, and
the seyir plays the role of the progression. The compiled program is the
factored rule of models/factored_rule.py with ajnas in place of chords:

    tonic = Aggregate(first slot, tokens)        tokens = observed pitch class
    maqam = Aggregate(first slot, rule_tokens)
    step  = SequenceMap(SEYIR[maqam][p], maqam, phase_next)
                                                 step = (jins, degree, focus)
    jins_next  = REAL[tonic][step]               jins type x root, one-hot
    focus_next = FOCUS[tonic][step]              pitch class, one-hot
    jins_pcs   = PCS[tonic][step]                the jins's pitch classes, multi-hot

Scope (decision 2026-12-01): the 12-tone maqamat only -- Ajam, Nahawand,
Kurd, Hijaz (with Nahawand above) and Nikriz -- on synthetic data. Quarter-
tone maqamat (Rast, Bayati, Saba, Sikah) are future work; they would need a
24-step pitch-class alphabet and a microtone flag in the CP tokenizer.

The jins and maqam tables follow standard Arabic maqam theory
(maqamworld.com). Each maqam has several common upper ajnas; one is chosen
per maqam so the rule is deterministic.
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.factored_rule import FactoredCompiledRule, Realisation

N_PC = 12
PC_NAMES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']

# jins -> semitones above its root (12-tone ajnas only)
AJNAS: dict[str, list[int]] = {
    'ajam':     [0, 2, 4, 5, 7],      # pentachord, major
    'nahawand': [0, 2, 3, 5, 7],      # pentachord, minor
    'kurd':     [0, 1, 3, 5],         # tetrachord, Phrygian
    'hijaz':    [0, 1, 4, 5],         # tetrachord, augmented second
    'nikriz':   [0, 2, 3, 6, 7],      # pentachord, raised 4th
}
JINS_NAMES = list(AJNAS)

# maqam -> (lower jins, ghammaz in semitones above the tonic, upper jins);
# the comment gives the usual tonic and the scale it spells there.
MAQAMAT: dict[str, tuple[str, int, str]] = {
    'ajam':     ('ajam', 7, 'ajam'),          # Bb: Bb C D Eb F | F G A Bb
    'nahawand': ('nahawand', 7, 'hijaz'),     # C:  C D Eb F G  | G Ab B C
    'kurd':     ('kurd', 5, 'nahawand'),      # D:  D Eb F G    | G A Bb C D
    'hijaz':    ('hijaz', 5, 'nahawand'),     # D:  D Eb F# G   | G A Bb C D
    'nikriz':   ('nikriz', 7, 'nahawand'),    # C:  C D Eb F# G | G A Bb C
}
MAQAM_NAMES = list(MAQAMAT)
USUAL_TONIC = {'ajam': 10, 'nahawand': 0, 'kurd': 2, 'hijaz': 2, 'nikriz': 0}

N_PHASES = 4


def seyir(maqam: str) -> list[tuple[str, int, int]]:
    """The four phases of a maqam as (jins, jins root, focal pitch), all in
    semitones above the tonic."""
    lower, gh, upper = MAQAMAT[maqam]
    return [(lower, 0, 0), (lower, 0, gh), (upper, gh, gh), (lower, 0, 0)]


def jins_token(jins: str, root_pc: int) -> int:
    """Index of a jins on a root in the jins_next alphabet (jins type x 12)."""
    return JINS_NAMES.index(jins) * N_PC + root_pc % N_PC


def jins_pcs(jins: str, root_pc: int) -> list[int]:
    return sorted({(root_pc + i) % N_PC for i in AJNAS[jins]})


def maqam_scale(maqam: str, tonic: int) -> list[int]:
    """Pitch classes of the whole maqam on a tonic (lower + upper jins)."""
    lower, gh, upper = MAQAMAT[maqam]
    return sorted(set(jins_pcs(lower, tonic)) | set(jins_pcs(upper, tonic + gh)))


def build_maqam_rule(maqamat: list[str] | None = None, **kwargs) -> FactoredCompiledRule:
    """Compile the named maqamat (default: all five) into one rule model.

    Rule ids are positions in `maqamat`. Views: 'jins_next' (60), 'focus_next'
    (12), 'jins_pcs' (12), 'step', 'computed', 'full'. kwargs go to
    FactoredCompiledRule (subbeats_per_chord, shift, input_shift, view, ...);
    one "chord" position is one phrase phase.
    """
    maqamat = list(maqamat or MAQAM_NAMES)
    for m in maqamat:
        if m not in MAQAMAT:
            raise ValueError(f'unknown maqam {m!r}; choose from {MAQAM_NAMES}')
    steps = sorted({s for m in maqamat for s in seyir(m)})
    step_id = {s: i for i, s in enumerate(steps)}
    prog = torch.tensor([[step_id[seyir(m)[p]] for p in range(N_PHASES)] for m in maqamat])

    def table(fn):
        return [[fn(t, s) for s in steps] for t in range(N_PC)]

    reals = [
        Realisation('jins_next', len(JINS_NAMES) * N_PC,
                    table(lambda t, s: [jins_token(s[0], t + s[1])])),
        Realisation('focus_next', N_PC, table(lambda t, s: [(t + s[2]) % N_PC])),
        Realisation('jins_pcs', N_PC, table(lambda t, s: jins_pcs(s[0], t + s[1]))),
    ]
    # The stream the rule implies: each phase's focal pitch class. Phase 0's
    # focus is the tonic, so the attention head reads the tonic off it.
    implied = torch.tensor([[[(t + seyir(m)[p][2]) % N_PC for p in range(N_PHASES)]
                             for t in range(N_PC)] for m in maqamat])

    kwargs.setdefault('view', 'jins_next')
    model = FactoredCompiledRule(n_tokens=N_PC, prog=prog, n_steps=len(steps),
                                 realisations=reals, implied_tokens=implied, **kwargs)
    model.rule_names = maqamat
    model.step_names = [f'{j}@+{r}->{f}' for j, r, f in steps]
    return model
