# Chapter 2 results

One file per experiment. Plan: [`docs/chapter2_plan.md`](../chapter2_plan.md).
Each file states what was run, the numbers, and what it implies.

| File | Experiment | Key result |
|---|---|---|
| [e0_e2.md](e0_e2.md) | E0 pilots, E1 surrogate mixture, E2 consistency objective, gold-definition diagnostic, label-format study (Aug to 21 Nov) | Each model reads the task best in the label format it was trained on |
| [e3_dg_trap.md](e3_dg_trap.md) | E3 DG-Trap A0-A3, sad-sink analysis, A2 vs Sym on fixed symbol draws (22-25 Nov) | A2 beats Sym with names by 5 points, trails it with symbols by 2.8; a third of that gap is copying |
| [e4_naming_eval.md](e4_naming_eval.md) | RAVDESS paraphrase, label1 test, strict rescore, pre-trained Qwen (26 Nov) | IT collapses under label1; Sym is the only model better with label1 than with names; the paper undercommits |
| [e5_trap_variants.md](e5_trap_variants.md) | A2 + span, symbol, paraphrase, KL, DPO (trained 26 Nov), unseen-task test, name-prior analysis (28 Nov) | Label names act as a learned prior that decides ambiguous audio; only the label1 gaps (about 10 points) are beyond noise |
| [e6_name_bias.md](e6_name_bias.md) | AF3 naming test (pre-trained, IT, Sym x3 seeds) and item-level name-bias analysis on both backbones (20 Dec) | A word-level name prior is shared by all recipes and both backbones; the recipe decides whether names help or hurt |
| [e7_calibration.md](e7_calibration.md) | Silent-audio calibration on Qwen and AF3 (pre-trained, IT, Sym, Qwen Mixed), seed 1 (21 Dec) | Helps pre-trained models a little; flat or worse for fine-tuned models, so silence does not capture the name prior |
| [e8_significance_ambiguity.md](e8_significance_ambiguity.md) | Seed-aware bootstrap on both backbones, Qwen IT and pre-trained under symbols, RAVDESS intensity as ambiguity proxy (21 Dec) | Ranking reversal is significant on both backbones; IT reverts to trained emotion words under symbols |
| [artifacts.md](artifacts.md) | Where predictions, logs and subsets live | |
