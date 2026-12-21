# E7: Silent-audio calibration

Test split, unseen tasks (RAVDESS-Song, Skit-S2I, MInDS fr, MInDS ko), seed 1, real names and generic label1..N names.
Each prediction stores `label_scores`: log p(label + EOS | audio, legend) and the same with silence of equal length.
Runs: `metrics/2026-12-21/cal_*` (SCORE_LABELS=1). Script: `docs/results/calibration.py`, per-task numbers in `calibration.csv`.

* gen: generated answer (strict, off-list is wrong)
* score: argmax over label scores with real audio
* cal: argmax of audio score minus silence score

Macro F1, mean of 4 tasks:

| Model | Run | real gen | real score | real cal | label1 gen | label1 score | label1 cal |
|---|---|---|---|---|---|---|---|
| Qwen | Pre-trained | 0.550 | 0.568 | 0.631 | 0.099 | 0.361 | 0.401 |
| Qwen | IT | 0.717 | 0.717 | 0.692 | 0.525 | 0.581 | 0.565 |
| Qwen | Sym | 0.627 | 0.665 | 0.684 | 0.692 | 0.726 | 0.650 |
| Qwen | Mixed | 0.656 | 0.656 | 0.670 | 0.703 | 0.710 | 0.703 |
| AF3 | Pre-trained | 0.613 | 0.680 | 0.690 | 0.062 | 0.475 | 0.502 |
| AF3 | IT | 0.794 | 0.794 | 0.791 | 0.595 | 0.667 | 0.667 |
| AF3 | Sym | 0.802 | 0.806 | 0.777 | 0.817 | 0.813 | 0.776 |

Observations:

1. Compared with score, calibration helps the pre-trained models (Qwen +0.06 with real names, AF3 +0.01) but not the fine-tuned ones: changes range from +0.02 to -0.08.
2. With label1 names, and for AF3 pre-trained and Qwen Sym with real names, most of the gain over gen comes from scoring the label list (off-list answers removed), not from subtracting silence.
3. RAVDESS gets worse for most fine-tuned runs (Qwen IT 0.660 to 0.536, AF3 Sym 0.585 to 0.502). Silence mostly favours neutral, calm or fearful.
4. Real vs label1 agreement (all items) rises only for Qwen Mixed on RAVDESS (49% to 73%) and for runs whose label1 answers were off-list. For IT and Sym it is flat or lower.
5. The silent prior favours balance_enquiry and latest_transactions, the same words that attract in the name-pull analysis (E6).

Conclusion: the content-free prior measured with silence is not the prior that acts on ambiguous audio, so silent-audio calibration does not remove name reliance in fine-tuned models.
