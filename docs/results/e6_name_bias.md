# E6: name bias per item, Qwen2-Audio and AF3 (20 Dec)

## What was run

- **AF3 naming test (new, 20 Dec).** Pre-trained AF3, AF3 IT (3 seeds) and AF3 Sym
  (3 seeds), all trained on hvb + cremad + minds14_en. Unseen test tasks (RAVDESS-Song,
  Skit, MInDS fr, MInDS ko), full test sets, zero-shot, speech only, legend on, under
  three namings in one job: real names, `fixed_draw1.json` symbols, `generic_shuf1.json`
  (label1..N). Launcher `hpc/submit_symbol_inference_test.sh`, run names `af_nt_*`,
  outputs in `metrics/2026-12-20/af_nt_*` and `logs_inference/2026-12-20/af_nt_*`.
- **Item-level analysis** of these and the existing Qwen predictions with
  [`name_bias.py`](name_bias.py); all numbers in [`name_bias.csv`](name_bias.csv).
  Qwen sources: base and IT/Sym/Wei/Flip real-name runs (1 to 3 Sep), `gl_*` label1
  runs (25 Nov), `dgtrap_A2_ep4_test` (DefCheck real names), `nt_A0sym` (Mixed).

Measures (same checkpoint, same items, real names vs label1, off-list label1 answers
excluded): name pull per label, items fixed/broken by real names, and inherited errors
(wrong answers equal to the pre-trained model's, against a within-class shuffle).

## AF3 macro F1, unseen-task average (3-seed means)

| AF3 | Real | Symbols | label1 |
|---|---|---|---|
| Pre-trained | 0.643 | 0.194 | 0.062 |
| IT | 0.794 | 0.370 | 0.579 |
| Sym | 0.781 | 0.560 | 0.792 |

AF3 IT answers off-list on every RAVDESS item under label1.

## Fixed / broken by real names, and inherited errors

| Model | Fixed | Broken | Inherited (chance) |
|---|---|---|---|
| Qwen IT | 134 | 34 | 27% (12%) |
| Qwen DefCheck | 118 | 66 | 17% (9%) |
| Qwen Sym | 108 | 116 | 10% (6%) |
| Qwen Mixed | 78 | 169 | 15% (7%) |
| Qwen Wei | n/a | n/a | 21% (9%) |
| Qwen Flip | n/a | n/a | 11% (6%) |
| AF3 IT (3 seeds) | 62 | 27 | 33% (13%) |
| AF3 Sym (3 seeds) | 66 | 70 | 56% (29%) |

## Findings

1. **Shared word-level pull.** `balance_enquiry` attracts and `lost` repels answers in
   all six recipe-backbone pairs; `calm` and `high_value_payment` are never reversed.
2. **The recipe sets the net effect.** Real names help IT on both backbones and are
   neutral to harmful for Sym and Mixed.
3. **Every fine-tuned model repeats the pre-trained model's errors above chance.** Which
   recipe inherits most depends on the backbone (Qwen: IT; AF3: Sym).
4. **Recipe-specific biases do not transfer across backbones.** Qwen Sym answers `sad` 0
   times on RAVDESS with real names in all 3 seeds (54 to 90 with symbols); AF3 Sym shows
   no sad avoidance but repels `abroad`.
5. Agreement between namings is high on clear tasks (MInDS fr 86 to 96%) and low on
   ambiguous ones (RAVDESS, MInDS ko), on both backbones.
