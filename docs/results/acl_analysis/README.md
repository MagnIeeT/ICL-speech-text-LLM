# ACL analysis, 29 Dec 2026

Offline analysis of saved predictions. The only new inference is the ten Qwen conflict runs of 29 Dec. Run any script with the `qwen` env python from this folder, after `python make_ids.py ids.json` (clip list, not in git).
`lib.py` aligns predictions to dataset clips and removes duplicate audio (RAVDESS-Song: 264 rows, 132 clips; Skit: 1400 rows, 1393 clips).
Accuracy is the mean over tasks. Intervals are 95% bootstrap over clips and seeds. Banking = Skit, MInDS French, MInDS Korean.

## 1. Can use definitions, but prefers names (AF3, banking) [conflict_vs_neutral.py, conflict_ci.py]

| Training | Right with label1..N | Conflict: follows definition | Conflict: follows name |
|---|---|---|---|
| Pre-trained | 68 | 12 | 61 |
| IT | 77 [73, 80] | 24 [19, 30] | 58 [54, 63] |
| Sym | 86 [83, 89] | 68 [63, 73] | 14 [9, 21] |
| Flip | 85 [82, 88] | 84 [81, 87] | 2 [1, 3] |

IT trails Sym by 9 points and Flip by 8 with neutral names, but by 44 and 60 points under conflict.
Conflict = a real name is shown next to another class's definition. Each run used a different random permutation.

Qwen, banking, 3 seeds, the same shuffles for every strategy [conflict_qwen.py, runs `metrics/2026-12-29/cf_qa_*`, on HF]:

| Training | Real names | Right with label1..N | Conflict: follows definition | Conflict: follows name |
|---|---|---|---|---|
| Pre-trained | 50 | 45 | 7 | 38 |
| IT | 76 | 65 [61, 69] | 21 [18, 24] | 49 [45, 53] |
| Sym | 69 | 67 [60, 73] | 60 [56, 63] | 12 [8, 16] |
| Flip | 74 | 66 [58, 72] | 73 [69, 77] | 2 [1, 4] |

Sym minus IT: neutral +2 [-5, 9], conflict +38 [34, 43]. Flip minus IT: neutral +1 [-7, 7], conflict +52 [48, 57].
Emotion, conflict, definition / name: IT 6 / 74, Sym 50 / 29 (seeds 74, 40, 35), Flip 69 / 7.
Cost: with correct real names Qwen Sym is below IT by 7 [3, 11] on banking and 14 [6, 22] on emotion.
Qwen IT stays confident when it follows the wrong name (mean answer probability 0.96 to 0.92; Sym 0.94 to 0.82). Same clips, but only those where the name still won.

Control, banking gap to IT under the two meaningless namings, credited (symbols, label1..N) [neutral_gap_two_namings.py]:
Qwen Sym +8, +1; Qwen Flip +9, +0; AF3 Sym +13, +8; AF3 Flip +11, +9. The conflict gaps (38 to 60) are far larger than either.

## 2. Renaming scores mix different failures [renaming_gap.py, renaming_gap_new_symbols.py, spelling_rescue_check.py]

Gap Sym minus IT over 4 tasks, strict scoring, then crediting near misspellings, free emotion words and copied definitions:

| Model | Names | Strict | Credited |
|---|---|---|---|
| Qwen | symbols | +19.6 [16.1, 23.3] | +5.4 [0.7, 9.7] |
| Qwen | label1..N | +17.9 [12.1, 23.4] | +3.2 [-2.7, 8.5] |
| AF3 | symbols | +20.8 [17.3, 25.1] | +18.5 [14.4, 22.7] |
| AF3 | label1..N | +22.3 [18.2, 26.1] | +5.9 [2.2, 10.1] |

Caveats: crediting free words measures recognition, not definition following. With forced choice, Qwen IT gets 0.44 on RAVDESS-Song
label1..N against 0.70 credited, so the model also fails to link the emotion to the given label. The AF3 symbol gap mostly remains.

## 3. Strategy-specific errors [strategy_errors.py, strategy_errors_stress.py]

When two checkpoints are both wrong, they pick the same wrong class more often if trained the same way
(Qwen real names 0.74 vs 0.50, AF3 0.77 vs 0.60; permutation p at most 0.01 in all 12 tests).
A held-out checkpoint's strategy is identified from its errors in 58 of 63 cases (chance about 1 in 3 or 4).
Limits: weakens when the names change, especially on AF3, and does not carry from Qwen to AF3.

## 4. No general name effect on class choice [name_effect.py]

Real vs meaningless names changes the class no more than symbols vs label1..N, except Qwen Sym, Flip and Mixed on RAVDESS-Song.

## 5. Names are not forgotten, they are overruled (AF3, validation clips, 2 seeds) [names_only_and_training_recipes.py]

Validation clips are disjoint from the test clips, so this also repeats section 1 on new audio.

| Training | Right with names only, no definitions | On those same clips, conflict: definition / name |
|---|---|---|
| IT | 79, 78 | 19 / 77, 25 / 70 |
| Sym | 82, 79 | 72 / 21, 76 / 16 |

No names-only run exists for Flip, Sym seed 3, IT seed 3 or the pre-trained model.

## 6. Flip training stops using names even when they are the only clue (Qwen, ONE seed) [qwen_missing_definition.py]

Banking, real names, the right class's definition removed: IT 0.75 to 0.63, Sym 0.67 to 0.56, Flip 0.73 to 0.28, Mixed 0.70 to 0.39.
Same runs, conflict, definition / name: IT 0.22 / 0.49, Sym 0.57 / 0.09, Flip 0.72 / 0.01, Mixed 0.71 / 0.03.

## 7. Symbols help only if the definition is the only clue in training (AF3, validation) [names_only_and_training_recipes.py]

Banking, conflict, follows the name: Sym with definitions 17 [14, 21]; Sym with demos only 31 [26, 36]; Sym with definitions and demos 42 [36, 48].
IT stays at 58 to 65 in all three versions.

## 8. High accuracy does not reveal the preference (AF3, 9 trained checkpoints) [accuracy_vs_conflict.py]

Real-name banking accuracy is 80 to 88 for all, while name-following is 1 to 61.
IT follows the wrong name most on EASY clips (71%, clips every other strategy gets right with label1..N), so it is not a fallback for hard audio [conflict_by_clip_and_name.py].
It holds for never-trained Skit names (67%) as for trained MInDS English names (75%) [conflict_trained_vs_new_tasks.py].

## 9. One misspelt symbol explains the grouped-label collapse (AF3) [grouped_labels_speech_text.py, veld_check.py]

Three custom groups named vfeld, qomr, tirsk. IT scores 0.39 on speech and 0.45 on text; Sym 0.67 and 0.74.
IT writes "veld" instead of "vfeld". Counting it as vfeld gives IT 0.66 and 0.68. "veld" is on a vfeld clip 79% of the time (42% by chance).
With category_1 to category_3, IT has no collapse (0.64). DG-ICL section "User-Defined Speech Clustering" reads this collapse as lexical shortcuts.

## 10. Null or weak results, report honestly

Rewording definitions with real names shown changes banking answers equally often for IT, Sym and Flip (10.3, 9.5, 11.2%) [reworded_definitions.py].
Adding one demo per class at test does not help: credited symbol accuracy IT 0.66 to 0.67, Sym 0.80 to 0.79 [test_time_demos.py].

## Closest prior work

arXiv 2611.09457 (text): fine-tuning on original names strengthens the original mapping over reassigned definitions. It separates invalid outputs.
It does not compare IT, symbol and flipped training, and does not cover audio. arXiv 2611.28929 (DG-ICL) reports the renaming and counterfactual scores.
