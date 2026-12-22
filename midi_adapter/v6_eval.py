"""
v6 evaluation: does the generation follow the CHORD cadence?

v4 and v5 scored roots, which cannot distinguish a major cadence from the
minor one on the same tonic -- their root sequences are identical. v6's rule is
over the 24 triads, so the headline here is an exact chord match, and the root
and quality numbers are the diagnostic split of it:

    chord_acc   the generated bar's chord IS the cadence's chord
    root_acc    its root is right                 (v4/v5's question)
    qual_acc    its third is right                (what v4/v5 could not see)

A model that reads the tonic correctly and then holds major produces
root_acc 1.000 and chord_acc 0.25 on a minor cadence, which is exactly the
failure v4/v5's metrics read as perfect.

Three hypotheses are scored on every generation, so a failure is named rather
than guessed:

    rule        CADENCE[tonic chord]                  -- the result
    parallel    CADENCE[same root, other mode]        -- "right tonic, wrong
                mode": identical roots, so v4/v5 would call this a success
    relative    CADENCE[relative major or minor]      -- drift to the host's
                tonal prior, the "Am as vi of C major" reading. Its roots are
                disjoint from the rule's, so this one also craters root_acc

Chords are read from a generated bar the way the whole pipeline reads them:
the root from slot 0 of the bar's downbeat, the quality from the
duration-weighted major-against-minor third over the rest of the bar. Same
definition as census_v6_quality, prepare_v6_data and the adapter's own
_tonic_chord, so nothing can drift between selection, conditioning and
scoring.

    # no checkpoints: the Data and Pretrain rows only, which is also the
    # scorer's self-test -- Data MUST come out at chord_acc 1.000, because
    # prepare_v6_data selected those spans for matching the cadence
    python -m midi_adapter.v6_eval --data_prefix data/v6_chordal --data_only

    python -m midi_adapter.v6_eval --data_prefix data/v6_chordal \\
        --base_ckpt <v0.42>.ckpt --ckpt_dir checkpoints_v6 \\
        --runs cp_yy_frozen_v6_s1 cp_yy_lora_v6_s1
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import types

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cp_transformer import RoFormerSymbolicTransformer
from midi_adapter.cp_yinyang import CPYinyangTransformer
from midi_adapter.v4_eval import generate, write_midi
# Already solved there: train_cp_yinyang names its series by whichever
# metric it monitored, so the best checkpoint is the MAX unseen_acc or the
# MIN val_loss -- not the alphabetically first, and never last.ckpt, which
# carries no metric at all.
from midi_adapter.cp_results_table import best_ckpt
from midi_adapter.generate_synthetic_bass import DURATION_TEMPLATES
from midi_adapter.evaluate_cp_yinyang import _report_load
from midi_adapter.generate_v6_patterns import (
    PATTERNS, bass_signatures, pattern_class,
)
from midi_adapter.v7_rules import V7Rules
from models.chord_tracr_rule_model import (
    ChordTracrRuleModel, CHORD_NAMES, N_CHORDS, N_POS, N_ROOTS, chord_index,
    chord_root, chord_is_minor,
)

METRICS = ('chord_acc', 'root_acc', 'qual_acc')
HYPOTHESES = ('rule', 'parallel', 'relative')
# Whole-sequence verdicts, in priority order: a sequence is assigned the first
# hypothesis whose cadence EVERY generated bar plays (exact chord, voiced);
# 'other' when none does.
VERDICTS = HYPOTHESES + ('other',)


def corrupt(tonic: torch.Tensor, how: str, rng: torch.Generator) -> torch.Tensor:
    """A deliberately WRONG tonic chord to hand the rule model.

    The intervention v6 turns on. The adapter reads its tonic chord from the
    prompt, so feeding it a different one asks the question no accuracy number
    answers on its own: is the cadence channel load-bearing, or is the host
    doing this from the prompt alone? The v5 analysis makes that the sharp
    question -- those adapters already produced harmonic minor at 0.97-0.99
    with no quality channel at all, matching the corpus's own 0.981.

      follows the corrupted cadence  -> the channel drives the output
      follows the true one           -> the channel is decoration

    'parallel' keeps the root and flips the mode, which is the subtlest lie:
    the roots it implies are identical, so only the thirds can reveal which
    cadence was followed. 'relative' and 'shift' change the roots too, so they
    show up in root_acc as well.
    """
    if how == 'parallel':
        return (tonic + N_CHORDS // 2) % N_CHORDS
    if how == 'relative':
        return torch.tensor([relative_of(int(c)) for c in tonic],
                            device=tonic.device)
    if how == 'shift':
        # Same mode, root up a tritone: maximally far in root space while
        # leaving the mode untouched, so root_acc alone separates them.
        return (tonic + 6) % N_ROOTS + (tonic // N_ROOTS) * N_ROOTS
    if how == 'random':
        return torch.randint(0, N_CHORDS, tonic.shape, generator=rng,
                             device=tonic.device)
    raise ValueError(f'unknown --corrupt_tonic {how!r}')


def parallel_of(tonic: int) -> int:
    """Same root, other mode -- identical roots, so v4/v5 cannot tell them apart."""
    return (tonic + N_CHORDS // 2) % N_CHORDS


def relative_of(tonic: int) -> int:
    """A major tonic's relative minor, or a minor tonic's relative major."""
    r = chord_root(tonic)
    return (chord_index((r - 3) % 12, True) if not chord_is_minor(tonic)
            else chord_index((r + 3) % 12, False))


# ---------------------------------------------------------------------------
# Prompt pool, keyed on the tonic CHORD
# ---------------------------------------------------------------------------

def load_chord_pool(paths: list[str], window: int, split_ratio: int = 10,
                    split: str = 'val'):
    """{tonic chord: [(file, song index, raw window), ...]}.

    The val split as FramedDataset defines it (index % split_ratio == 1), in
    file order, so the pool is deterministic and disjoint from what a model
    trained on that file saw. A song shorter than `window` is skipped: the
    Data row needs a real continuation to score.
    """
    pool: dict[int, list] = collections.defaultdict(list)
    for p in paths:
        data = torch.load(p, weights_only=True)
        length = torch.load(p[:-3] + '.length.pt', weights_only=True)
        chords = torch.load(p[:-3] + '.chords.pt', weights_only=True)
        start = torch.cumsum(length, 0) - length
        for i in range(len(length)):
            r = i % split_ratio
            keep = (split == 'all' or (split == 'val' and r == 1)
                    or (split == 'test' and r == 0)
                    or (split == 'train' and r > 1))
            if not keep or int(length[i]) < window:
                continue
            s = int(start[i])
            pool[int(chords[i])].append((os.path.basename(p), i, data[s:s + window]))
    return pool


def load_pattern_pool(path: str, window: int, split: str, per_pattern: int):
    """{tonic chord: [(file, song index, raw window, pattern), ...]} for data
    written by generate_v6_patterns: up to `per_pattern` prompts for every
    (tonic chord, bass pattern) cell, from `split` as FramedDataset defines
    it, in file order."""
    data = torch.load(path, weights_only=True)
    length = torch.load(path[:-3] + '.length.pt', weights_only=True)
    chords = torch.load(path[:-3] + '.chords.pt', weights_only=True)
    pats = torch.load(path[:-3] + '.patterns.pt', weights_only=True)
    start = torch.cumsum(length, 0) - length
    pool: dict[int, list] = collections.defaultdict(list)
    taken = collections.Counter()
    for i in range(len(length)):
        r = i % 10
        keep = (split == 'all' or (split == 'val' and r == 1)
                or (split == 'test' and r == 0) or (split == 'train' and r > 1))
        cell = (int(chords[i]), int(pats[i]))
        if not keep or int(length[i]) < window or taken[cell] >= per_pattern:
            continue
        taken[cell] += 1
        s = int(start[i])
        pool[cell[0]].append((os.path.basename(path), i, data[s:s + window],
                              cell[1]))
    return dict(pool)


# ---------------------------------------------------------------------------
# Reading chords out of generated tokens
# ---------------------------------------------------------------------------

def read_bar_chords(gen: torch.Tensor, spc: int):
    """(roots, is_minor, voiced) each (B, n_bars), from processed tokens.

    gen : (B, T, subseq) processed tokens, T a whole number of bars.
    root    pitch class in slot 0 of the bar's downbeat -- the bass, which is
            where prepare_v6_data puts it and what its invariant checks
    quality duration-weighted mass on the major third against the minor,
            relative to that root, over the bar with slot 0 excluded
    voiced  False where neither third sounds, so a bar with no third is not
            silently counted as major
    """
    B, T, W2 = gen.shape
    n_bars = T // spc
    pairs = gen[:, :n_bars * spc, :].reshape(B, n_bars, spc, W2 // 2, 2)
    valid = (pairs[..., 0] < 127) & (pairs[..., 1] >= 128)
    pitch = pairs[..., 1] % 128
    roots = (pitch[:, :, 0, 0] % 12).clamp(0, 11)              # (B, n_bars)

    body = valid.clone()
    body[:, :, :, 0] = False                                   # drop the bass
    dur_idx = (pairs[..., 1] // 128 - 1).clamp(0, len(DURATION_TEMPLATES) - 1)
    dur = torch.as_tensor(DURATION_TEMPLATES, device=gen.device,
                          dtype=torch.float32)[dur_idx]
    t = torch.arange(spc, device=gen.device).view(1, 1, spc, 1)
    w = torch.minimum(dur, (spc - t).float()).clamp(min=0) * body
    rel = (pitch - roots[:, :, None, None]) % 12
    maj = (w * (rel == 4)).sum((2, 3))
    mino = (w * (rel == 3)).sum((2, 3))
    return roots, mino > maj, (maj + mino) > 0


def chord_tone_counts(gen: torch.Tensor, spc: int, want: torch.Tensor):
    """(hits, notes) each (B, n_bars): how many of a bar's notes are tones of
    the chord `want` (B, n_bars, ids 0..23) asks for there.

    A note is one sounding note event in the processed tokens -- the same
    validity test read_bar_chords uses (a real program, a real pitch), bass
    included -- counted once at its onset, whatever its length. A chord tone
    is a pitch class in {root, third, fifth} of the wanted triad: third +3 for
    minor, +4 for major, fifth +7.
    """
    B, T, W2 = gen.shape
    n_bars = T // spc
    pairs = gen[:, :n_bars * spc, :].reshape(B, n_bars, spc, W2 // 2, 2)
    valid = (pairs[..., 0] < 127) & (pairs[..., 1] >= 128)
    pc = (pairs[..., 1] % 128) % 12                              # (B, bars, spc, poly)
    root = (want % 12)[:, :, None, None]
    third = (root + torch.where(want >= 12, 3, 4)[:, :, None, None]) % 12
    fifth = (root + 7) % 12
    tone = (pc == root) | (pc == third) | (pc == fifth)
    return (tone & valid).sum((2, 3)), valid.sum((2, 3))


def score(gen: torch.Tensor, tonic: torch.Tensor, rule: ChordTracrRuleModel,
          n_prompt: int, spc: int, extra: dict | None = None) -> dict:
    """Per-sample scores for each hypothesis, plus a per-bar-index breakdown.

    `extra` adds named hypotheses keyed on their own tonic chords -- used by
    --corrupt_tonic to score the generation against the cadence the rule model
    was actually FED, beside the one the data says it should follow.
    """
    roots, is_min, voiced = read_bar_chords(gen, spc)
    B, n_bars = roots.shape
    got = roots + 12 * is_min.long()
    bar0 = n_prompt // spc                       # the first GENERATED bar
    phases = (torch.arange(n_bars, device=gen.device) + bar0) % N_POS
    cad = rule.cadence.to(gen.device)

    out: dict = {}
    hyps = [('rule', tonic),
            ('parallel', torch.tensor([parallel_of(int(c)) for c in tonic],
                                      device=gen.device)),
            ('relative', torch.tensor([relative_of(int(c)) for c in tonic],
                                      device=gen.device))]
    hyps += list((extra or {}).items())
    for name, idx in hyps:
        want = cad[idx][:, phases]                           # (B, n_bars)
        chord_hit = (got == want) & voiced
        root_hit = roots == (want % 12)
        qual_hit = (is_min == (want >= 12)) & voiced
        out[f'{name}/chord_acc'] = chord_hit.float().mean(1)
        out[f'{name}/root_acc'] = root_hit.float().mean(1)
        out[f'{name}/qual_acc'] = qual_hit.float().mean(1)
        out[f'_{name}/whole'] = chord_hit.all(1)             # (B,) bool
        if name == 'rule':
            out['_per_bar'] = chord_hit.float()              # (B, n_bars)
            out['_phases'] = phases
            out['_ct_hits'], out['_ct_notes'] = chord_tone_counts(gen, spc, want)
    out['unvoiced'] = (~voiced).float().mean(1)

    # Whole-sequence verdict: which cadence did the WHOLE continuation follow?
    # Stored as a per-sample code and as one-hot fractions, so the per-chord
    # mean times n is a count of sequences.
    verdict = torch.full((B,), len(HYPOTHESES), dtype=torch.long, device=gen.device)
    for i in reversed(range(len(HYPOTHESES))):
        verdict[out[f'_{HYPOTHESES[i]}/whole']] = i
    for i, v in enumerate(VERDICTS):
        out[f'whole/{v}'] = (verdict == i).float()
    out['_verdict'] = verdict
    out['_got'] = got
    return out


def score_v7(prompt: torch.Tensor, gen: torch.Tensor, tonic: torch.Tensor,
             rules: V7Rules, n_prompt: int, spc: int) -> dict:
    """score() for the v7 rule SET: a generated bar is right if it is the
    chord some progression still alive in its cycle plays there, where alive
    is decided by the roots of the cycle's earlier bars -- prompt and
    generated -- exactly as the v7 rule model decides it. Same keys as
    score(), plus '_cycle_rule': per sample, the progression each fully
    generated cycle played (index into rules.rules, or -1 for none)."""
    both = torch.cat([prompt, gen], dim=1)
    roots, is_min, voiced = read_bar_chords(both, spc)
    got_all = roots + 12 * is_min.long()
    B, n_all = roots.shape
    bar0 = n_prompt // spc
    n_bars = n_all - bar0
    out: dict = {}
    hyps = [('rule', tonic),
            ('parallel', torch.tensor([parallel_of(int(c)) for c in tonic])),
            ('relative', torch.tensor([relative_of(int(c)) for c in tonic]))]
    got_l = got_all.tolist()
    for name, idx in hyps:
        chord_hit = torch.zeros(B, n_bars, dtype=torch.bool)
        root_hit = torch.zeros(B, n_bars, dtype=torch.bool)
        qual_hit = torch.zeros(B, n_bars, dtype=torch.bool)
        want = torch.zeros(B, n_bars, dtype=torch.long)
        for b in range(B):
            t = int(idx[b])
            for k in range(n_bars):
                bar = bar0 + k
                c0 = bar - bar % 4
                allowed = rules.allowed_chords(t, got_l[b][c0:bar], bar % 4)
                g = got_l[b][bar]
                v = bool(voiced[b, bar])
                chord_hit[b, k] = v and g in allowed
                same_root = [a for a in allowed if a % 12 == g % 12]
                root_hit[b, k] = bool(same_root)
                qual_hit[b, k] = v and any((a >= 12) == (g >= 12) for a in allowed)
                # the chord the rule asks for: the one played if allowed, else
                # the allowed chord on the played root, else the commonest
                want[b, k] = (g if g in allowed else same_root[0] if same_root
                              else min(allowed))
        out[f'{name}/chord_acc'] = chord_hit.float().mean(1)
        out[f'{name}/root_acc'] = root_hit.float().mean(1)
        out[f'{name}/qual_acc'] = qual_hit.float().mean(1)
        out[f'_{name}/whole'] = chord_hit.all(1)
        if name == 'rule':
            out['_per_bar'] = chord_hit.float()
            out['_phases'] = (torch.arange(n_bars) + bar0) % N_POS
            out['_ct_hits'], out['_ct_notes'] = chord_tone_counts(gen, spc, want.to(gen.device))
    out['unvoiced'] = (~voiced[:, bar0:]).float().mean(1)
    verdict = torch.full((B,), len(HYPOTHESES), dtype=torch.long)
    for i in reversed(range(len(HYPOTHESES))):
        verdict[out[f'_{HYPOTHESES[i]}/whole']] = i
    for i, v in enumerate(VERDICTS):
        out[f'whole/{v}'] = (verdict == i).float()
    out['_verdict'] = verdict
    out['_got'] = got_all[:, bar0:]
    # v7's main metric: is each 4-bar cycle LEGAL -- do its four chords, as
    # exact voiced triads, equal one of the progressions on the tonic? Which
    # chord a bar should be depends on the progression its cycle follows, so
    # the cycle, not the bar, is the unit that is right or wrong. Bars of the
    # prompt count as the tonic chord they are given as (bar 0 = I by
    # construction); generated bars as read, an unvoiced bar making its cycle
    # illegal. With a 1-bar prompt and 7 generated bars: cycle 1 = bars 0-3
    # (prompt + 3 generated), cycle 2 = bars 4-7.
    cyc, legal = [], torch.zeros(B, (n_all + 3) // 4)
    n_cyc = n_all // 4
    for b in range(B):
        t = int(tonic[b])
        row = []
        for j in range(n_cyc):
            c0 = 4 * j
            chords = [t if k < bar0 and k == 0 else got_l[b][k] for k in range(c0, c0 + 4)]
            ok_voiced = all(k < bar0 or bool(voiced[b, k]) for k in range(c0, c0 + 4))
            r = rules.cycle_rule(t, chords)
            r = r if (r is not None and ok_voiced) else -1
            legal[b, j] = float(r >= 0)
            row.append(r)
        cyc.append(row)
    legal = legal[:, :n_cyc]
    out['cycle/legal'] = legal.mean(1)                    # fraction of a sequence's cycles
    out['cycle/all_legal'] = legal.all(1).float()         # every cycle legal
    for j in range(n_cyc):
        out[f'cycle/legal_c{j + 1}'] = legal[:, j]
    out['_cycle_rule'] = cyc
    out['_voiced'] = voiced[:, bar0:]
    return out


# ---------------------------------------------------------------------------

def eval_entry(label, model, is_adapter, base, pool, rule, args, device,
               per_bar_acc, midi_dir=None, corrupt_how=None):
    """{tonic chord: {metric: value}} averaged over that chord's prompts."""
    spc = args.beats_per_chord
    total = args.n_prompt_beats + args.n_gen_beats
    out = {}
    if midi_dir:                 # a rerun replaces this model's files
        d = os.path.join(midi_dir, label)
        if os.path.isdir(d):
            for fn in os.listdir(d):
                if fn == 'index.tsv' or (fn.startswith('chord_') and fn.endswith('.mid')):
                    os.remove(os.path.join(d, fn))
    for tonic, items in sorted(pool.items()):
        if not items:
            continue
        win = torch.stack([it[2] for it in items]).to(device)
        proc = base.preprocess(win.long(), torch.zeros(len(items), dtype=torch.long,
                                                       device=device))
        prompt = proc[:, :args.n_prompt_beats]
        tn = torch.full((len(items),), tonic, device=device, dtype=torch.long)
        extra = None
        if corrupt_how and is_adapter:
            # Override what the adapter reads off the prompt, so the rule model
            # is fed a cadence the music does not follow. Patched on the
            # instance rather than in cp_yinyang: the adapter's own extractor
            # stays the one that trained, and this lie exists only here.
            fed = corrupt(tn, corrupt_how, torch.Generator(device=device).manual_seed(0))
            model._tonic_chord = types.MethodType(
                lambda self, _x, _f=fed: _f, model)
            extra = {'fed': fed}
        if model is None:                       # the DATA row: the real continuation
            gen = proc[:, args.n_prompt_beats:total]
        else:
            gen = generate(model, is_adapter, prompt, total, args.temperature, device)
        if isinstance(rule, V7Rules):
            sc = score_v7(prompt, gen, tn.cpu(), rule, args.n_prompt_beats, spc)
        else:
            sc = score(gen, tn, rule, args.n_prompt_beats, spc, extra)
        out[tonic] = {k: float(v.mean()) for k, v in sc.items()
                      if not k.startswith('_')}
        out[tonic]['n'] = len(items)
        if '_cycle_rule' in sc:
            # v7: which progression each fully generated cycle played
            cnt = collections.Counter(r for row in sc['_cycle_rule'] for r in row)
            out[tonic]['cycles'] = {('illegal' if r < 0 else rule.rules[r]): n
                                    for r, n in cnt.items()}
        # Chord tones against the RULE cadence, pooled over this tonic's
        # prompts: note counts per generated bar, summed later across tonics
        # so every note weighs the same.
        out[tonic]['ct_hits'] = sc['_ct_hits'].sum(0).tolist()
        out[tonic]['ct_notes'] = sc['_ct_notes'].sum(0).tolist()
        if len(items[0]) > 3:
            # Pattern prompts: per-pattern sums, and whether each generated
            # bar's bass still plays the prompt's own pattern.
            _, pat_prompt = bass_signatures(prompt, spc)
            rhy_gen, pat_gen = bass_signatures(gen, spc)
            bp = out[tonic].setdefault('by_pat', {})
            for j, it in enumerate(items):
                ref = pat_prompt[j][0]
                ref_r = tuple(t for t, _ in ref)
                d = bp.setdefault(int(it[3]), collections.Counter())
                d['n'] += 1
                d['chord'] += float(sc['rule/chord_acc'][j])
                d['whole'] += float(sc['_rule/whole'][j])
                d['ct_hits'] += int(sc['_ct_hits'][j].sum())
                d['ct_notes'] += int(sc['_ct_notes'][j].sum())
                d['bars'] += len(pat_gen[j])
                d['rhythm_kept'] += sum(r == ref_r for r in rhy_gen[j])
                d['pattern_kept'] += sum(q == ref for q in pat_gen[j])
        pb = sc['_per_bar'].mean(0)
        for i, v in enumerate(pb.tolist()):
            per_bar_acc[label][i].append(v)
        if midi_dir:
            # EVERY prompt's generation, named by tonic, prompt number and the
            # whole-sequence verdict, plus one line per file in index.tsv
            # with the chords read off each generated bar.
            d = os.path.join(midi_dir, label)
            os.makedirs(d, exist_ok=True)
            both = torch.cat([prompt, gen], dim=1)
            with open(os.path.join(d, 'index.tsv'), 'a') as f:
                for j, it in enumerate(items):
                    fname, song = it[0], it[1]
                    v = VERDICTS[int(sc['_verdict'][j])]
                    pat = f'_{PATTERNS[int(it[3])]}' if len(it) > 3 else ''
                    name = f'chord_{CHORD_NAMES[tonic]}{pat}_p{j}_{v}.mid'
                    write_midi(both[j], base.tokenizer, os.path.join(d, name))
                            # a bar with no third reads as major; '?' marks it unvoiced
                    vo = sc.get('_voiced')
                    bars = ' '.join(CHORD_NAMES[int(c)] + ('' if vo is None or bool(vo[j, k]) else '?')
                                    for k, c in enumerate(sc['_got'][j]))
                    cyc = ''
                    if '_cycle_rule' in sc:
                        cyc = '\t' + ' | '.join('illegal' if r < 0 else rule.rules[r]
                                                for r in sc['_cycle_rule'][j])
                    f.write(f'{name}\t{CHORD_NAMES[tonic]}\t{v}\t'
                            f'{fname}:{song}\t{bars}{cyc}\n')
    return out


# Config buffers recorded by CPYinyangTransformer. Absent from older
# checkpoints, in which case the command line supplies the value.
_CONFIG_BUFFERS = ('rule_subbeats_per_chord', 'rule_key_select_first',
                   'rule_rate_bar', 'strict_causal')


def load_v6_adapter(ck: str, args) -> CPYinyangTransformer:
    """Rebuild a v6 adapter exactly as it trained, then load its weights.

    Two silent failures this replaces. (1) train_cp_yinyang's Lightning wrapper
    holds the adapter as `self.model`, so every key in the .ckpt starts with
    `model.`; loading that with strict=False into a bare CPYinyangTransformer
    matched NOTHING and left a randomly initialised host and adapter, which is
    what the first v6 tables scored. (2) The rebuild took lora_rank,
    rule_input, rule_rate and rule_key_select from defaults rather than from
    the run, so LoRA and the noinput encoder were dropped even when the keys
    lined up. Everything recoverable is now read from the checkpoint, and a
    load that leaves any real weight missing stops the eval.
    """
    raw = torch.load(ck, map_location='cpu')
    sd = raw.get('state_dict', raw) if isinstance(raw, dict) else raw
    if any(k.startswith('model.') for k in sd):
        sd = {k[len('model.'):]: v for k, v in sd.items() if k.startswith('model.')}

    def buf(name):
        return next((v for k, v in sd.items() if k.endswith(name)), None)

    n_layers = [6, 12, 24, 32][args.model_size]
    n_adapters = len({int(m.group(1)) for k in sd
                      for m in [re.search(r'yinyang_attn\.(\d+)\.', k)] if m})
    n_skip = n_layers // n_adapters if n_adapters else args.n_skip
    lora_rank = next((v.shape[0] for k, v in sd.items() if 'lora_A' in k), 0)
    rule_input = ('ar_state' if any('rule_input_encoder.fc_out' in k for k in sd)
                  else 'tokens')
    w1 = next((v for k, v in sd.items()
               if k.endswith('rule_input_encoder.fc1.weight')), None)
    enc_type = 'mlp' if (w1 is not None or rule_input == 'tokens') else 'linear'
    enc_hidden = w1.shape[0] if w1 is not None else 64
    spc, rr, ks, sc = (buf(n) for n in _CONFIG_BUFFERS)

    cfg = dict(
        adapter_rank=args.adapter_rank, n_skip=n_skip, lora_rank=lora_rank,
        rule_mode=args.rule_mode, rule_view=args.rule_view,
        rule_input=rule_input, rule_enc_type=enc_type, rule_enc_hidden=enc_hidden,
        rule_subbeats_per_chord=int(spc) if spc is not None else args.beats_per_chord,
        rule_rate=('bar' if bool(rr) else 'beat') if rr is not None else 'bar',
        rule_key_select=('first' if bool(ks) else 'phase0') if ks is not None else 'first',
        strict_causal=bool(sc) if sc is not None else False,
        chord_minor_pattern=args.minor_pattern)

    base = RoFormerSymbolicTransformer(size=args.model_size)
    # The pretrained host first, so an adapter-only state dict still sits on
    # the right host; a full Lightning checkpoint then overwrites it.
    if args.base_ckpt and os.path.exists(args.base_ckpt):
        bst = torch.load(args.base_ckpt, map_location='cpu')
        base.load_state_dict(bst.get('state_dict', bst))
    ad = CPYinyangTransformer(base_model=base, **cfg)
    # The rule model has no weights, only buffers it rebuilds from the cadence
    # table. Runs trained with --rule_mode chord saved that table
    # (rule_model.cadence, persistent); chord_compiled keeps all its buffers
    # non-persistent. A saved rule buffer is therefore not a weight to load
    # but a record to CHECK: it must equal what the rebuild computed, else
    # the eval would score against a different cadence than the run trained on.
    own = dict(ad.named_buffers())
    for k in [k for k in sd if k.startswith('rule_model.')]:
        if k in ad.state_dict():
            continue                     # persistent here too: loads normally
        v = sd.pop(k)
        mine = own.get(k)
        if mine is None or mine.shape != v.shape or not torch.equal(mine.cpu(), v.cpu()):
            raise SystemExit(f'{ck}: saved {k} differs from the rebuilt rule model '
                             f'({args.rule_mode}); refusing to score it')
        print(f'  {k}: saved by the run, equal to the rebuilt rule -- checked')
    missing, unexpected = ad.load_state_dict(sd, strict=False)
    _report_load(missing, unexpected)
    real_missing = [k for k in missing
                    if not k.startswith('base.')
                    and not any(k.endswith(c) for c in _CONFIG_BUFFERS)]
    if real_missing or unexpected:
        raise SystemExit(f'{ck}: rebuild does not match the checkpoint -- '
                         f'{len(real_missing)} adapter weights missing '
                         f'({real_missing[:3]}), {len(unexpected)} unexpected '
                         f'({unexpected[:3]}). Refusing to score a model that '
                         f'did not load.')
    print(f'    loaded {len(sd)} tensors  n_skip={n_skip} lora_rank={lora_rank} '
          f'rule_input={rule_input} spc={cfg["rule_subbeats_per_chord"]} '
          f'rate={cfg["rule_rate"]} key_select={cfg["rule_key_select"]}')
    return ad


def row(per_chord: dict, chords: list[int], metric: str) -> float:
    vals = [(per_chord[c][metric], per_chord[c]['n'])
            for c in chords if c in per_chord]
    n = sum(w for _, w in vals)
    return sum(v * w for v, w in vals) / n if n else float('nan')


def pattern_report(entries, base, pool_ft, pool_us, rule, args, device):
    """Evaluate and report a generate_v6_patterns split: the same cadence and
    the same 24 tonic chords, prompted in bass patterns the model trained on
    and in patterns it never saw.

    Headline: chord_acc and chord-tone % on seen vs held-out patterns, the
    held-out side also split by how a pattern is new (recombined: rhythm and
    contour each seen, never together; new_rhythm: a rhythm never trained).
    Diagnostic: how many generated bars still play the PROMPT's bass pattern
    -- its rhythm alone, and rhythm plus contour -- which separates "kept the
    cadence but fell back to a trained pattern" from the reverse.
    """
    seen_ids = sorted({it[3] for v in pool_ft.values() for it in v})
    seen_names = [PATTERNS[i] for i in seen_ids]
    held_ids = sorted({it[3] for v in pool_us.values() for it in v})
    cls = {i: pattern_class(PATTERNS[i], seen_names) for i in seen_ids + held_ids}
    groups = [('seen', seen_ids), ('unseen', held_ids)]
    for c in ('recombined', 'new_rhythm', 'new_contour', 'new_both'):
        ids = [i for i in held_ids if cls[i] == c]
        if ids:
            groups.append((c, ids))

    res = {}                      # label -> {pattern id: Counter}
    per_bar = {}                  # (label, side) -> [acc per generated bar]
    with torch.no_grad():
        for label, model, is_ad in entries:
            print(f'  {label} ...', end='  ', flush=True)
            res[label] = collections.defaultdict(collections.Counter)
            for side, pool in (('seen_patterns', pool_ft), ('unseen_patterns', pool_us)):
                if not pool:
                    continue
                pba = collections.defaultdict(lambda: collections.defaultdict(list))
                md = (os.path.join(args.save_midi_dir, side)
                      if args.save_midi_dir else None)
                pc = eval_entry(label, model, is_ad, base, pool, rule, args,
                                device, pba, md, None)
                for tonic, d in pc.items():
                    for pid, cnt in d.get('by_pat', {}).items():
                        res[label][pid].update(cnt)
                bars = sorted(pba[label])
                per_bar[(label, side)] = [sum(pba[label][b]) / len(pba[label][b])
                                          for b in bars]
            print('done')

    def agg(label, ids, key, denom):
        n = sum(res[label][i][denom] for i in ids)
        return sum(res[label][i][key] for i in ids) / n if n else float('nan')

    names = [g for g, _ in groups]
    w = max(26, max(len(l) for l in res) + 2)

    def table(title, key, denom, scale=1.0, fmt='.3f'):
        print('\n' + title)
        print(f'{"model":<{w}}' + ''.join(f'{g:>12}' for g in names))
        for label in res:
            print(f'{label:<{w}}' + ''.join(
                f'{scale * agg(label, ids, key, denom):>12{fmt}}' for _, ids in groups))

    print('\n' + '=' * 78)
    print('BASS-PATTERN generalization  (seen: ' + ' '.join(seen_names) + ')')
    for c in ('recombined', 'new_rhythm', 'new_contour', 'new_both'):
        ids = [PATTERNS[i] for i in held_ids if cls[i] == c]
        if ids:
            print(f'  {c:<11}: ' + ' '.join(ids))
    table('chord_acc, rule cadence (mean over prompts)', 'chord', 'n')
    table('chord tones: % of generated notes that are root/3rd/5th of the '
          'cadence chord (notes pooled)', 'ct_hits', 'ct_notes', 100.0, '.1f')
    table('whole sequence follows the rule cadence (fraction of prompts)',
          'whole', 'n')
    table('diagnostic: generated bars whose bass keeps the PROMPT\'s rhythm',
          'rhythm_kept', 'bars')
    table('diagnostic: generated bars whose bass keeps the prompt\'s whole '
          'pattern (rhythm + contour)', 'pattern_kept', 'bars')

    ids_all = seen_ids + held_ids
    print('\nchord_acc per pattern  (* held out)')
    hdr = ''.join(f'{PATTERNS[i] + ("*" if i in held_ids else ""):>16}' for i in ids_all)
    print(f'{"model":<{w}}{hdr}')
    for label in res:
        print(f'{label:<{w}}' + ''.join(
            f'{agg(label, [i], "chord", "n"):>16.3f}' for i in ids_all))
    print('\npattern kept per pattern  (* held out)')
    print(f'{"model":<{w}}{hdr}')
    for label in res:
        print(f'{label:<{w}}' + ''.join(
            f'{agg(label, [i], "pattern_kept", "bars"):>16.3f}' for i in ids_all))

    for side in ('seen_patterns', 'unseen_patterns'):
        rows = [(l, per_bar[(l, side)]) for l in res if (l, side) in per_bar]
        if not rows:
            continue
        nb = len(rows[0][1])
        p0 = args.n_prompt_beats // args.beats_per_chord
        print(f'\nchord_acc by generated bar [{side}]  (cycle bar in brackets)')
        print(f'{"model":<{w}}' + ''.join(
            f'{f"b{b + 1}[{(b + p0) % N_POS}]":>9}' for b in range(nb)))
        for l, v in rows:
            print(f'{l:<{w}}' + ''.join(f'{x:>9.3f}' for x in v))

    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out) or '.', exist_ok=True)
        with open(args.json_out, 'w') as f:
            json.dump({
                'protocol': vars(args), 'mode': 'bass_pattern',
                'seen': seen_names, 'unseen': [PATTERNS[i] for i in held_ids],
                'classes': {PATTERNS[i]: cls[i] for i in ids_all},
                'groups': {g: {l: {k: agg(l, ids, k, d) for k, d in
                                   (('chord', 'n'), ('whole', 'n'),
                                    ('ct_hits', 'ct_notes'),
                                    ('rhythm_kept', 'bars'),
                                    ('pattern_kept', 'bars'))}
                               for l in res} for g, ids in groups},
                'per_pattern': {l: {PATTERNS[i]: dict(res[l][i]) for i in ids_all}
                                for l in res},
                'per_bar': {f'{l}|{s}': v for (l, s), v in per_bar.items()},
            }, f, indent=2)
        print(f'\nwrote {args.json_out}')


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    p.add_argument('--data_prefix', required=True,
                   help='e.g. data/v6_chordal; reads _finetune and _unseen')
    p.add_argument('--base_ckpt', default=None)
    p.add_argument('--ckpt_dir', default=None)
    p.add_argument('--runs', nargs='*', default=[])
    p.add_argument('--data_only', action='store_true',
                   help='no checkpoints: the Data row alone, which is the '
                        "scorer's self-test -- it must read chord_acc 1.000")
    p.add_argument('--model_size', type=int, default=1)
    p.add_argument('--adapter_rank', type=int, default=256)
    p.add_argument('--n_skip', type=int, default=1)
    p.add_argument('--beats_per_chord', type=int, default=16)
    p.add_argument('--n_prompt_beats', type=int, default=16)
    p.add_argument('--n_gen_beats', type=int, default=112)
    p.add_argument('--n_trials', type=int, default=5)
    p.add_argument('--temperature', type=float, default=0.0)
    p.add_argument('--minor_pattern', default='harmonic',
                   choices=['harmonic', 'natural'])
    p.add_argument('--rule_view', default='root_next')
    p.add_argument('--rule_mode', default='chord_compiled',
                   choices=['chord', 'chord_compiled', 'ruleset_compiled'],
                   help='the rule model the adapters trained with. Both give '
                        'identical rule streams on the generation path, so an '
                        'older chord checkpoint also scores correctly under '
                        'chord_compiled; pass the one that trained for clarity')
    p.add_argument('--split', default='val',
                   choices=['val', 'test', 'train', 'all'])
    p.add_argument('--corrupt_tonic', default=None,
                   choices=['parallel', 'relative', 'shift', 'random'],
                   help='the intervention: feed the rule model a WRONG tonic '
                        'chord and report whether the generation follows the '
                        'cadence it was fed or the one the music follows. '
                        "parallel keeps the root and flips the mode, so only "
                        'the thirds can tell them apart')
    p.add_argument('--pattern_trials', type=int, default=2,
                   help='bass-pattern data only: prompts per (tonic chord, '
                        'pattern) cell, on each side of the split')
    p.add_argument('--save_midi_dir', default=None)
    p.add_argument('--json_out', default=None)
    args = p.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    total = args.n_prompt_beats + args.n_gen_beats
    if args.rule_mode == 'ruleset_compiled':
        # v7: the rule SET, scored per bar against the progressions still
        # possible in its cycle (score_v7).
        if args.corrupt_tonic:
            sys.exit('--corrupt_tonic is not defined for the v7 rule set: its '
                     'rule model reads the tonic from the stream, not the prompt')
        rule = V7Rules(minor_pattern=args.minor_pattern)
    else:
        rule = ChordTracrRuleModel(minor_pattern=args.minor_pattern)

    ft = f'{args.data_prefix}_finetune.pt'
    us = f'{args.data_prefix}_unseen.pt'
    pattern_mode = os.path.exists(ft[:-3] + '.patterns.pt')
    if pattern_mode:
        # generate_v6_patterns data: the SAME 24 tonic chords on both sides,
        # split on the bass pattern instead. Seen-pattern prompts from the
        # finetune file's val split; held-out patterns were never trained on,
        # so any of their songs is a fair prompt.
        pool_ft = load_pattern_pool(ft, total, args.split, args.pattern_trials)
        pool_us = (load_pattern_pool(us, total, 'all', args.pattern_trials)
                   if os.path.exists(us) else {})
        if not pool_ft:
            sys.exit(f'no prompts in {ft}')
        n_ft = sum(len(v) for v in pool_ft.values())
        n_us = sum(len(v) for v in pool_us.values())
        print(f'BASS-PATTERN split: {n_ft} seen-pattern prompts, {n_us} '
              f'held-out-pattern prompts, {args.pattern_trials} per '
              f'(tonic chord, pattern), all 24 tonic chords on both sides')
        print(f'protocol: {args.n_prompt_beats}-subbeat prompt + {args.n_gen_beats} '
              f'generated, bar = {args.beats_per_chord}, T = {args.temperature}')
    else:
        pool_ft = load_chord_pool([ft], total, split=args.split) if os.path.exists(ft) else {}
        pool_us = load_chord_pool([us], total, split='all') if os.path.exists(us) else {}
        # The held-out chords are never trained on, so every one of their spans is
        # fair game as a prompt; the finetune chords use the val split only.
        pool = {**pool_ft, **pool_us}
        pool = {c: v[:args.n_trials] for c, v in pool.items() if v}
        seen = sorted(pool_ft)
        unseen = sorted(pool_us)
        if not pool:
            sys.exit(f'no prompts: {ft} / {us} missing, or no span reaches '
                     f'{total} subbeats')
        print(f'prompts: {sum(len(v) for v in pool.values())} over '
              f'{len(pool)} tonic chords  (finetune {len(seen)}, unseen {len(unseen)})')
        print(f'protocol: {args.n_prompt_beats}-subbeat prompt + {args.n_gen_beats} '
              f'generated, bar = {args.beats_per_chord}, T = {args.temperature}')
        print(f'unseen chords: {" ".join(CHORD_NAMES[c] for c in unseen) or "none"}')

    base = RoFormerSymbolicTransformer(size=args.model_size)
    if args.base_ckpt and os.path.exists(args.base_ckpt):
        st = torch.load(args.base_ckpt, map_location='cpu')
        base.load_state_dict(st.get('state_dict', st))
        print(f'host: {args.base_ckpt}')
    elif not args.data_only:
        print('WARNING: no --base_ckpt; the host is randomly initialised')
    base = base.to(device).eval()

    entries = [('Data', None, False)]
    if not args.data_only:
        entries.append(('Pretrain', base, False))
        for run in args.runs:
            ck = best_ckpt(os.path.join(args.ckpt_dir, run)) if args.ckpt_dir else None
            if ck is None:
                print(f'  {run}: no monitored checkpoint in '
                      f'{os.path.join(args.ckpt_dir or ".", run)} -- skipped')
                continue
            if run.startswith('cp_bass_ft'):
                # The Finetune baseline: v0.42 trained on the same finetune
                # data with no adapter and no rule. finetune_cp_bass trains the
                # RoFormer itself as the LightningModule, so its keys carry no
                # prefix and must load completely.
                ft = RoFormerSymbolicTransformer(size=args.model_size)
                sd = torch.load(ck, map_location='cpu')
                ft.load_state_dict(sd.get('state_dict', sd), strict=True)
                entries.append((run, ft.to(device).eval(), False))
            else:
                ad = load_v6_adapter(ck, args)
                entries.append((run, ad.to(device).eval(), True))
            print(f'  {run}: {os.path.basename(ck)}')

    if pattern_mode:
        return pattern_report(entries, base, pool_ft, pool_us, rule, args, device)

    per_chord_all, per_bar_acc = {}, collections.defaultdict(
        lambda: collections.defaultdict(list))
    with torch.no_grad():
        for label, model, is_ad in entries:
            print(f'  {label} ...', end='  ', flush=True)
            per_chord_all[label] = eval_entry(
                label, model, is_ad, base, pool, rule, args, device,
                per_bar_acc, args.save_midi_dir, args.corrupt_tonic)
            print('done')

    print('\n' + '=' * 78)
    print('the rule hypothesis')
    hdr = f'{"model":<26}' + ''.join(f'{m:>13}' for m in METRICS) + f'{"unvoiced":>11}'
    print(hdr)
    for label in per_chord_all:
        pc = per_chord_all[label]
        cells = ''.join(f'{row(pc, sorted(pc), "rule/" + m):>13.3f}' for m in METRICS)
        print(f'{label:<26}{cells}{row(pc, sorted(pc), "unvoiced"):>11.3f}')

    print('\nfinetune chords vs held-out chords, on chord_acc')
    print(f'{"model":<26}{"finetune":>12}{"unseen":>12}'
          f'{"unseen major":>14}{"unseen minor":>14}')
    for label, pc in per_chord_all.items():
        um = [c for c in unseen if not chord_is_minor(c)]
        un = [c for c in unseen if chord_is_minor(c)]
        print(f'{label:<26}{row(pc, seen, "rule/chord_acc"):>12.3f}'
              f'{row(pc, unseen, "rule/chord_acc"):>12.3f}'
              f'{row(pc, um, "rule/chord_acc"):>14.3f}'
              f'{row(pc, un, "rule/chord_acc"):>14.3f}')

    print('\nwhich cadence did it actually follow? (chord_acc per hypothesis)')
    print(f'{"model":<26}' + ''.join(f'{h:>12}' for h in HYPOTHESES))
    for label, pc in per_chord_all.items():
        print(f'{label:<26}' + ''.join(
            f'{row(pc, sorted(pc), h + "/chord_acc"):>12.3f}' for h in HYPOTHESES))
    print('  parallel high with rule low = read the tonic, defaulted to the')
    print('  other mode -- the failure v4/v5 metrics score as perfect.')

    print('\nwhich cadence did the WHOLE sequence follow? (number of sequences;')
    print('  a sequence counts for a cadence only if every generated bar plays it)')
    for part, chords in (('all', None), ('finetune', seen), ('unseen', unseen)):
        print(f'  [{part}]')
        print(f'  {"model":<24}' + ''.join(f'{v:>10}' for v in VERDICTS) + f'{"n":>7}')
        for label, pc in per_chord_all.items():
            cs = sorted(pc) if chords is None else [c for c in chords if c in pc]
            n = sum(pc[c]['n'] for c in cs)
            cnt = [round(sum(pc[c][f'whole/{v}'] * pc[c]['n'] for c in cs))
                   for v in VERDICTS]
            print(f'  {label:<24}' + ''.join(f'{x:>10d}' for x in cnt) + f'{n:>7d}')

    if isinstance(rule, V7Rules):
        print('\nv7 MAIN METRIC: 4-bar cycle legality -- a cycle is legal when its four')
        print('  chords (exact voiced triads) are one of the progressions on the tonic.')
        print('  c1 = bars 0-3 (bar 0 is the prompt, counted as the tonic), c2 = bars 4-7;')
        print('  both = every cycle of the sequence legal (fraction of sequences)')
        cyc_keys = sorted(k for k in next(iter(next(iter(per_chord_all.values())).values()))
                          if k.startswith('cycle/legal_c'))
        print(f'  {"model":<24}' + ''.join(
            f'{p + " " + ("both" if k == "cycle/all_legal" else k.split("_")[-1]):>11}'
            for p in ('all', 'fine', 'uns') for k in cyc_keys + ['cycle/all_legal']))
        for label, pc in per_chord_all.items():
            cells = []
            for chords in (None, seen, unseen):
                cs = sorted(pc) if chords is None else [c for c in chords if c in pc]
                cells += [row(pc, cs, k) for k in cyc_keys + ['cycle/all_legal']]
            print(f'  {label:<24}' + ''.join(f'{x:>11.3f}' for x in cells))
        print('\nv7: which progression did each 4-bar cycle play? (c1 and c2 pooled;')
        print('  fraction of cycles; illegal = no progression of the set)')
        names = list(rule.rules) + ['illegal']
        for part, chords in (('all', None), ('finetune', seen), ('unseen', unseen)):
            print(f'  [{part}]')
            print(f'  {"model":<24}' + ''.join(f'{v:>12}' for v in names) + f'{"cycles":>8}')
            for label, pc in per_chord_all.items():
                cs = sorted(pc) if chords is None else [c for c in chords if c in pc]
                tot = collections.Counter()
                for c in cs:
                    tot.update(pc[c].get('cycles', {}))
                n = sum(tot.values())
                print(f'  {label:<24}' + ''.join(f'{tot[v] / max(n, 1):>12.3f}' for v in names)
                      + f'{n:>8d}')

    if args.corrupt_tonic:
        print(f'\nINTERVENTION: the rule model was fed a {args.corrupt_tonic} '
              'tonic chord, not the one the music follows')
        print(f'{"model":<26}{"follows FED":>13}{"follows TRUE":>14}'
              f'{"fed root":>11}{"fed qual":>10}')
        for label, pc in per_chord_all.items():
            if label == 'Data':
                continue        # no model, so nothing was fed anything
            print(f'{label:<26}{row(pc, sorted(pc), "fed/chord_acc"):>13.3f}'
                  f'{row(pc, sorted(pc), "rule/chord_acc"):>14.3f}'
                  f'{row(pc, sorted(pc), "fed/root_acc"):>11.3f}'
                  f'{row(pc, sorted(pc), "fed/qual_acc"):>10.3f}')
        print('  FED high, TRUE low  -> the cadence channel drives the output')
        print('  TRUE high, FED low  -> the channel is ignored; the prompt alone')
        print('                         is doing the work, as v5 suggested it might')

    print('\nchord_acc by generated bar index (cycle bar in brackets)')
    bars = sorted(next(iter(per_bar_acc.values())))
    print(f'{"model":<26}' + ''.join(
        f'{f"b{b + 1}[{(b + 1 + args.n_prompt_beats // args.beats_per_chord - 1) % N_POS}]":>9}'
        for b in bars))
    for label in per_chord_all:
        print(f'{label:<26}' + ''.join(
            f'{sum(per_bar_acc[label][b]) / len(per_bar_acc[label][b]):>9.3f}'
            for b in bars))

    def ct(pc, chords, bar=None):
        cs = [c for c in chords if c in pc]
        h = sum(pc[c]['ct_hits'][bar] if bar is not None else sum(pc[c]['ct_hits'])
                for c in cs)
        n = sum(pc[c]['ct_notes'][bar] if bar is not None else sum(pc[c]['ct_notes'])
                for c in cs)
        return 100.0 * h / n if n else float('nan')

    print('\nchord tones: % of generated notes that are root/3rd/5th of the')
    print('  chord the rule cadence asks for in that bar (notes pooled)')
    print(f'{"model":<26}{"all":>9}{"finetune":>10}{"unseen":>9}'
          f'{"uns maj":>9}{"uns min":>9}')
    for label, pc in per_chord_all.items():
        um = [c for c in unseen if not chord_is_minor(c)]
        un = [c for c in unseen if chord_is_minor(c)]
        print(f'{label:<26}{ct(pc, sorted(pc)):>9.1f}{ct(pc, seen):>10.1f}'
              f'{ct(pc, unseen):>9.1f}{ct(pc, um):>9.1f}{ct(pc, un):>9.1f}')
    for part, chords in (('all', None), ('finetune', seen), ('unseen', unseen)):
        print(f'\nchord tones % by generated bar index [{part}]  (cycle bar in brackets)')
        print(f'{"model":<26}' + ''.join(
            f'{f"b{b + 1}[{(b + 1 + args.n_prompt_beats // args.beats_per_chord - 1) % N_POS}]":>9}'
            for b in bars))
        for label, pc in per_chord_all.items():
            cs = sorted(pc) if chords is None else chords
            print(f'{label:<26}' + ''.join(f'{ct(pc, cs, b):>9.1f}' for b in bars))

    print('\nper tonic chord, chord_acc, DATA row only -- the scorer self-test  (* held out)')
    for mino in (False, True):
        for half in (range(6), range(6, 12)):
            cells = []
            for r in half:
                c = chord_index(r, mino)
                v = per_chord_all[next(iter(per_chord_all))].get(c)
                tag = '*' if c in unseen else ' '
                cells.append(f'{CHORD_NAMES[c]:>4}{tag}'
                             + (f'{v["rule/chord_acc"]:>6.2f}' if v else '     -'))
            print('  ' + '  '.join(cells))

    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out) or '.', exist_ok=True)
        with open(args.json_out, 'w') as f:
            json.dump({'protocol': vars(args),
                       'unseen': [CHORD_NAMES[c] for c in unseen],
                       'per_chord': {l: {CHORD_NAMES[c]: v for c, v in pc.items()}
                                     for l, pc in per_chord_all.items()},
                       'per_bar': {l: {str(b): sum(v) / len(v)
                                       for b, v in d.items()}
                                   for l, d in per_bar_acc.items()}}, f, indent=2)
        print(f'\nwrote {args.json_out}')


if __name__ == '__main__':
    main()
