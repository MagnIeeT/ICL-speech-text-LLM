# E8: Seed-aware significance, Qwen symbols runs, intensity as ambiguity (21 Dec)

New runs (test split, unseen tasks, fixed_draw1 symbols): `metrics/2026-12-21/fx_IT_s{1,2,3}` (Qwen IT) and `fx_base` (Qwen pre-trained).
Scripts: `bootstrap.py` (sets qwen_real, qwen_sym, af_real, af_label1; `--tasks` for subsets), `per_task.py`, `ambiguity.py`.

## Unseen-task macro F1, Qwen2-Audio (seed means)

| Recipe | Real | Symbols | label1 |
|---|---|---|---|
| Pre-trained | 0.550 | 0.294 | 0.099 |
| IT | 0.723 | 0.486 | 0.591 |
| DefCheck | 0.684 | 0.639 | 0.549 |
| Sym | 0.633 | 0.659 | 0.692 |
| Mixed (seed 1) | 0.656 | 0.641 | 0.703 |

Qwen IT under symbols answers emotion words (sad, fear, happy) instead of the shown symbols on 96% of RAVDESS clips (100%, 87%, 100% per seed).

## Paired bootstrap, 1000 resamples, delta of seed means with items and seeds resampled

| Backbone | Comparison | Naming | Delta | 95% CI |
|---|---|---|---|---|
| Qwen | IT vs Sym | real | +0.089 | [+0.064, +0.114] |
| Qwen | IT vs Mixed | real | +0.067 | [+0.043, +0.092] |
| Qwen | Mixed vs Sym | real | +0.022 | [-0.005, +0.046] |
| Qwen | Sym vs IT | symbols | +0.173 | [+0.139, +0.208] |
| AF3 | IT vs Sym | real | +0.014 | [-0.017, +0.050] |
| AF3 | Sym vs IT | label1 | +0.213 | [+0.173, +0.255] |
| AF3 | Sym vs IT | label1, intent tasks only | +0.094 | [+0.052, +0.142] |

## RAVDESS intensity (actor-defined) as ambiguity proxy

Agreement real vs label1 (on-list label1 answers, neutral excluded), strong vs normal intensity:
Qwen IT 95/92, DefCheck 78/73, Sym 70/68, Mixed 58/48; AF3 Sym 74/71 (seeds pooled). Lower on normal intensity for all five; small effect.
