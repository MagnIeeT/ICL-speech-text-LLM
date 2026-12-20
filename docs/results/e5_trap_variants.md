# E5: DG-Trap variants, one change each on top of A2 (26-28 Nov)

Index: [README](README.md).

## Training (26 Nov, full data, 5 epochs, seed 1, GPUs 1-6)

Common: `TRAP_COND_SPAN=gold` (cond loss scored only on the damaged label's
tokens), validation modes `original,fresh,flipped,index`. Index mode names the
labels `label1..N` in alphabetical order. Checkpoint chosen by original-name
validation. Validation covers the trained tasks only (hvb, CREMA-D, MInDS en).

| Run | Change | Epoch | Original | Fresh symbols | Flipped | Index (label1) |
|---|---|---|---|---|---|---|
| `014933` A2 + span | baseline | 5 | 0.860 | 0.782 | 0.808 | 0.715 |
| `014938` A0 + symbol | symbol naming 1/4, no cond loss | 4 | 0.847 | 0.832 | 0.801 | **0.775** |
| `015019` A2 + symbol | symbol naming 1/4 | 5 | 0.842 | **0.836** | **0.811** | 0.726 |
| `015127` A2 + paraphrase | definitions reworded on 50% of steps | 5 | 0.844 | 0.768 | 0.787 | 0.601 |
| `015252` A2 + KL | KL to pre-trained Qwen, λ=0.1 | 5 | **0.865** | 0.753 | 0.794 | 0.567 |
| `015402` A2 + DPO | margins relative to pre-trained Qwen | 4 | 0.858 | 0.768 | 0.791 | 0.704 |

- Symbol naming is the only change that helps renamed validation (+5.4 fresh,
  hvb 0.58 to 0.66), at a cost of 1.8 points on original names.
- KL keeps the best original-name score but collapses on label1 (hvb 0.30,
  MInDS en 0.58). Paraphrase also drops. Both hurt the generic-name scenario.
- DPO changes little against the baseline.

## Test on unseen tasks (28 Nov)

RAVDESS, Skit, MInDS fr, MInDS ko, full test sets; modes `original` (names),
`fixed` with `fixed_draw1.json` (symbols) and `fixed_generic_shuf1` (label1,
`symbol_maps/generic_shuf1.json`), one job per checkpoint (`inference.py` now
runs several map files on one loaded model). Outputs:
`metrics/2026-11-28/nt_{span,A0sym,A2sym,para,kl,dpo}/`. Strict scorer.

Unseen-task average macro F1. New runs are seed 1; reference rows are 3-seed
means except Sym label1 (seed 1).

| Run | Names | Symbols | label1 | Worst of the three |
|---|---|---|---|---|
| IT (ref) | **0.722** | n/a | 0.591 | 0.591 |
| A2 (ref) | 0.684 | 0.639 | 0.549 | 0.549 |
| Sym (ref) | 0.633 | **0.659** | 0.692 | 0.633 |
| A2 + span | 0.668 | 0.629 | 0.588 | 0.588 |
| **A0 + symbol** | 0.656 | 0.641 | **0.703** | **0.641** |
| A2 + symbol | 0.696 | 0.634 | 0.577 | 0.577 |
| A2 + paraphrase | 0.693 | 0.630 | 0.516 | 0.516 |
| A2 + KL | 0.678 | 0.645 | 0.479 | 0.479 |
| A2 + DPO | 0.684 | 0.626 | 0.589 | 0.589 |

### Which differences are real

Two noise sources. Item noise: paired bootstrap over test items (1000
resamples, seed-1 runs, script `signif.py`). Seed noise: the 3-seed spread of
the reference models, A2 names ±0.007, symbols ±0.023, label1 0.494 to 0.581
(about ±0.05).

| Comparison (unseen avg) | Difference | 95% CI (items) | Verdict |
|---|---|---|---|
| A0 + symbol vs Sym, label1 | +0.012 | [-0.013, +0.035] | tie |
| A0 + symbol vs IT, label1 | +0.094 | [+0.061, +0.126] | real |
| A0 + symbol vs A2, label1 | +0.131 | [+0.102, +0.161] | real, beyond seed spread |
| A2 + KL vs A2 + span, label1 | -0.109 | [-0.135, -0.082] | real |
| IT vs A2, names | +0.029 | [+0.002, +0.056] | borderline |
| Sym vs A2, symbols | +0.033 | [+0.004, +0.059] | borderline |
| A2 + symbol vs A2 + span, names | +0.028 | [-0.001, +0.054] | not shown |
| A2 + paraphrase / DPO vs A2 + span, names | +0.025 / +0.016 | include 0 | not shown |
| A0 + symbol / KL vs A2 + span, symbols | +0.011 / +0.015 | include 0 | not shown |

Reading: only the label1 gaps (about 10 points) are clearly real. With names
and with symbols every model sits within about 3 points of the others, which
is the size of item plus seed noise. None of the one-change variants
(span, paraphrase, KL, DPO) is shown to help on names or symbols.

### RAVDESS: the models hear the emotion, the label name decides

Seed-1 runs, 264 items (48 per emotion, 24 neutral), script `rav_cmp.py`.

| Model, naming | Accuracy | calm recall | sad recall | fearful recall | Most-picked |
|---|---|---|---|---|---|
| IT, names | 0.75 | **0.00** | 1.00 | 0.92 | sad 94 |
| A2, names | 0.66 | **0.04** | 0.96 | 0.54 | sad 94 |
| Sym, names | 0.61 | 0.25 | **0.00** | 1.00 | fearful 118 |
| A0 + symbol, names | 0.57 | 0.08 | **0.08** | 0.88 | fearful 128 |
| **Sym, label1** | **0.78** | 0.50 | 0.88 | 0.83 | balanced |
| A0 + symbol, label1 | 0.72 | 0.62 | 1.00 | 0.46 | sad 90 |
| A2 + symbol, names | 0.77 | 0.71 | 0.83 | 0.75 | balanced |

- happy and angry are near 1.00 in every row. The errors are all among the
  low-arousal emotions (neutral, calm, sad, fearful), where the audio cue is weak.
- The same checkpoint changes behaviour when only the names change. Sym never
  says "sad" with names but gets 88% of sad items with label1 (0.78 accuracy,
  our best RAVDESS result). IT and A2 almost never say "calm" with names, while
  calm reaches 50 to 70% recall once the name is hidden.
- The direction of the bias depends on the training method: IT and A2 lean
  to "sad", Sym and A0 + symbol to "fearful". Pre-trained Qwen also never says
  "calm" (e4), so part of the prior is inherited and training reshapes it.

**Symbol-mode artefact.** In `fixed_draw1.json` angry is `iiasi`, which no
model copies (outputs `iiali`, `iias`, `iią`). Angry recall is 0 for every
model in symbol mode, so a sixth of RAVDESS is lost to copying. All draw-1
RAVDESS symbol numbers (25 Nov onward) carry this.

### The name prior on all unseen tasks

Same checkpoint, same items, names vs label1; only the names differ. Script
`name_prior.py`.

| Task | Same decision, names vs label1 | Prior strength |
|---|---|---|
| RAVDESS | 49 to 93% (IT 93% counts only its valid label1 answers; 21% are off-list) | strong |
| MInDS ko | 48 to 66% (accuracy about 0.5, weak audio) | strong |
| Skit | 80 to 86% (about 200 items flip per model) | moderate |
| MInDS fr | 85 to 93% (under 10 items flip per model) | none |

When names and label1 disagree, which one is right:

| Model | RAVDESS names / label1 | Skit names / label1 |
|---|---|---|
| IT | 10 / 0 | 98 / 28 |
| A2 | 30 / 16 | 75 / 44 |
| Sym | 12 / **56** | 84 / 35 |
| A0 + symbol | 34 / **74** | 33 / **87** |

Labels that gain picks from their name in at least 3 of 5 models: RAVDESS
fearful and angry (sad and calm lose); Skit unauthorised_transaction,
balance_enquiry, dispatch_status, card_issue (lost, outstanding_balance,
activate_card, ifsc_code lose); MInDS ko abroad, high_value_payment (atm_limit
loses).

Correction to the first reading of the table above: the label1 drops of A2
and A2 + symbol on MInDS fr are off-list outputs (33% and 47% invalid), not
wrong choices. On the items they do answer they agree with names 86% of the
time. The cond loss damages answering in the `labelN` format, not the
decision.

### Summary for discussion

1. **All trained models read the definitions and the audio well enough to
   decide; what differs is how much the label name pulls the decision.**
   With the name hidden (label1), Sym and A0 + symbol reach 0.69 to 0.70 and
   beat IT by 9 points (significant).
2. **The label name acts as a learned prior.** It matters only where the audio
   is ambiguous (RAVDESS low-arousal emotions, Korean MInDS, confusable Skit
   intents) and not where the audio is clear (MInDS fr).
3. **The direction of the prior comes from the training method** (IT/A2 to
   "sad", Sym/A0 + symbol to "fearful"), on top of a prior the pre-trained model
   already has (never "calm").
4. **The prior is not always harmful.** For IT and A2 the name is mostly
   useful information (Skit 98 vs 28 for IT); for Sym and A0 + symbol it mostly
   biases (RAVDESS 12 vs 56 and 34 vs 74).
5. **The one-change variants did not move names or symbols** beyond noise.
   Symbol naming without the cond loss (A0 + symbol) is the only change with a
   clear gain, and only on label1.

So the target for a method is not "ignore the names" but "use the name only as
much as the audio leaves the decision open, and without a method-specific bias".

### Ideas to test next (28 Nov)

Goal: a method whose decision does not depend on the label names when the
audio is not clear, on unseen and trained tasks alike.

- **A. Ensemble over namings (inference only).** Ask under names, label1 and a
  few symbol draws, map back, average label scores. Costs K passes; mainly a
  check that the name prior explains the gap.
- **B. No-audio calibration (inference only, first to run).** Score every label
  with the real audio and with silent audio; the silent score is the model's
  name prior; subtract it. Also measures each model's prior per label directly,
  which tests why the direction differs by training method. Contextual
  calibration exists for text ICL; not shown for audio LLMs with definitions.
- **C. Name-consistency training.** Same instance under names and under symbols
  or label1; loss makes the two label distributions agree after mapping back.
  E2 tried this but had the logit-row bug (found 22 Nov), so it was never
  tested properly.
- **D. Prior-flattening loss.** Extra pass with silent audio during training;
  push the label distribution toward uniform, so the name prior is trained away
  while audio-driven decisions stay.
- Also check the name prior on trained tasks (hvb is the weakest), from the
  `original` vs `index` validation predictions.
- Word dropout of non-deciding words has never been ablated; candidate to drop.
