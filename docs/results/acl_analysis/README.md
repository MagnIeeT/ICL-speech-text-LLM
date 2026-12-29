# ACL analysis, 29 Dec 2026

**Short version in simple words: `FINDINGS.md`.**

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
| Pre-trained | 53 | 45 | 9 | 39 |
| IT | 76 | 65 [61, 69] | 21 [18, 24] | 49 [45, 53] |
| Sym | 73 | 67 [60, 73] | 63 [59, 67] | 12 [8, 16] |
| Flip | 74 | 66 [58, 72] | 73 [69, 77] | 2 [1, 4] |

Sym minus IT: neutral +2 [-5, 9], conflict +42 [37, 46]. Flip minus IT: neutral +1 [-7, 7], conflict +52 [48, 57].
Emotion, conflict, definition / name: IT 6 / 74, Sym 50 / 29 (seeds 74, 40, 35), Flip 69 / 7.
Cost: with correct real names Qwen Sym is below IT by 3 [0, 6] on banking and 14 [6, 22] on emotion.
Qwen IT stays confident when it follows the wrong name (mean answer probability 0.96 to 0.92; Sym 0.94 to 0.82). Same clips, but only those where the name still won.

Control, banking gap to IT under the two meaningless namings, credited (symbols, label1..N) [neutral_gap_two_namings.py]:
Qwen Sym +8, +1; Qwen Flip +9, +0; AF3 Sym +13, +8; AF3 Flip +11, +9. The conflict gaps (42 to 60) are far larger than either.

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

## 6. If only the right class lacks a definition, Flip avoids it (Qwen, ONE seed) [qwen_missing_definition.py]

This does NOT mean Flip cannot use names: with all definitions removed it scores like IT on banking (section 14).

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

## 11. Per task (both models, 3 seeds) [per_task.py]

Name-following, Sym minus IT, is negative with an interval that excludes zero in all 8 model and task pairs (-26 to -48); Flip minus IT likewise (-31 to -66).

| Task | Qwen IT def/name | Qwen Sym | Qwen Flip | AF3 IT | AF3 Sym | AF3 Flip |
|---|---|---|---|---|---|---|
| RAVDESS-Song | 6/74 | 50/29 | 69/7 | 3/71 | 23/42 | 66/4 |
| Skit | 25/57 | 72/12 | 79/2 | 20/68 | 72/19 | 90/2 |
| MInDS fr | 26/55 | 74/15 | 88/2 | 35/59 | 78/12 | 94/0 |
| MInDS ko | 12/34 | 43/8 | 53/3 | 17/49 | 53/12 | 69/3 |

- Skit is the cleanest case: Qwen IT beats Sym with real names (86 vs 81), symbols (82 vs 78) and label1..N (80 vs 75), yet follows the wrong name on 57%.
- Emotion resists symbol training: AF3 Sym still follows the name more than the definition (42 vs 23) and Qwen Sym varies by seed (definition 74, 40, 35). Only Flip removes it.
- Korean mixes ability with preference: IT is also 14 (Qwen) and 16 (AF3) points behind Sym with label1..N, so do not lead with it.
- On Skit the same names pull in both models (per-class name share, IT, Qwen vs AF3, r = 0.76, 14 classes). Not on MInDS fr (0.15) or ko (-0.49), which have few clips per class.

## 12. The strategy, not the backbone, sets the trust on banking [definition_share.py]

Definition answers as a share of definition plus name answers, Qwen / AF3: pre-trained 19 / 16, IT 30 / 29, Sym 84 / 83, Flip 97 / 98.
Sym seeds spread by about 10 points, so part of the match is luck. It fails on emotion for Sym (63 / 35).

## 13. A name is followed more when it is printed lower in the list [list_position.py]

Banking, wrong-name test, class held fixed. Name share from first to last line: IT +0.39 (Qwen), +0.37 (AF3); Sym +0.37, +0.44; Flip 0.
Line-permutation p at most 0.001 for IT and Sym; no single line drives it. The IT and Sym gap stays in every third of the list (top third 0.53 vs 0.09 and 0.57 vs 0.08).
Caveat: definitions always sit on the same line, so position is tied to the definition. A shuffled-order run is needed to prove it.

## 14. Same clues usable, different clue trusted (both models, 3 seeds) [names_only_test.py, matched_clues.py]

Banking accuracy. Names only = real names, no definitions. Definitions only = label1..N with definitions.

| Training | Names + definitions | Names only | Definitions only | Conflict: definition / name |
|---|---|---|---|---|
| Pre-trained | 53 | 48 | 47 | 9 / 39 |
| IT | 76 | 68 [64, 72] | 66 | 21 / 49 |
| Sym | 73 | 66 [62, 71] | 67 | 63 / 12 |
| Flip | 74 | 65 [61, 69] | 66 | 73 / 2 |

Names only, Sym minus IT -2 [-6, 3], Flip minus IT -3 [-7, 0]. Emotion differs: names only IT 72, Sym 60, Flip 52.

AF3, banking:

| Training | Names + definitions | Names only | Definitions only | Conflict: definition / name |
|---|---|---|---|---|
| Pre-trained | 72 | 65 | 68 | 12 / 61 |
| IT | 85 | 76 [72, 80] | 78 | 24 / 58 |
| Sym | 84 | 79 [75, 83] | 86 | 68 / 14 |
| Flip | 87 | 75 [72, 79] | 86 | 84 / 2 |

Names only on AF3: Sym minus IT +3 [-2, 7], Flip minus IT -1 [-5, 3]. With definitions only, IT is still about 8 behind.

**Matched clips, the headline test.** Only clips the same checkpoint gets right with the name alone AND with the definition alone, so both clues are known to work. In conflict, follows definition / name (banking, 95% CI for definition):

| Training | Qwen | AF3 |
|---|---|---|
| Pre-trained | 13 / 65 [9, 19] | 15 / 79 [10, 19] |
| IT | 21 / 63 [16, 27] | 27 / 69 [22, 33] |
| Sym | 80 / 14 [73, 89] | 78 / 16 [72, 84] |
| Flip | 97 / 0 [94, 99] | 96 / 1 [93, 98] |

Every seed agrees. Emotion: IT 0 / 100 and 1 / 98, Sym 68 / 29 and 30 / 67, Flip 95 / 3 and 96 / 2. Read emotion with care: with label1..N, IT often answers with a free emotion word, so "definition alone" is not clean there.
Few matched clips for Qwen on MInDS French and Korean (3 to 76 per run); Skit has 826 to 1120.

## 15. Why Sym trails IT with real names (Qwen) [why_sym_loses.py, two_classes.py]

Sym always answers with a listed name, so this is not a format problem. Two classes explain most of the gap.

| Class | Test | IT | Sym |
|---|---|---|---|
| branch_address (Skit) | names only | 90 | 90 |
| | names + definitions | 39 | 0 (says ifsc_code) |
| sad (RAVDESS) | symbols / label1..N | 99 / 99 | 85 / 94 |
| | names + definitions | 100 | 0 (says fearful) |

branch_address: its definition resembles that of ifsc_code, and Sym follows it over a good name. sad: the definition works, but the real name turns Sym away.
Without sad, Sym beats IT on RAVDESS (Qwen 74 vs 69, AF3 67 vs 63). Mixed (1 seed) fails on the same classes (8 and 8). On AF3, sad is also the Sym weak spot (38 vs 96); branch_address is not.

## 16. Combining strategies: plain Flip is already enough on banking, voting is not clearly better [best_of_both.py, best_of_both_ci.py, vote_split_half.py]

Accuracy with right names / with wrong names (the definition counts as correct). Majority vote, ties go to the first member.
"3 prompts" = the same checkpoint asked with names shown, with symbols and with label1..N.

| System | Models | Passes | Banking Qwen | Banking AF3 | Emotion Qwen | Emotion AF3 |
|---|---|---|---|---|---|---|
| IT, names shown | 1 | 1 | 76 / 21 | 85 / 24 | 74 / 6 | 69 / 3 |
| Sym, names shown | 1 | 1 | 73 / 63 | 84 / 68 | 61 / 50 | 62 / 23 |
| Flip, names shown | 1 | 1 | 74 / 73 | 87 / 84 | 61 / 69 | 62 / 66 |
| IT names + Sym symbols + Flip symbols | 3 | 3 | 76 / 71 | 86 / 72 | 74 / 54 | 65 / 58 |
| Sym, 3 prompts | 1 | 3 | 76 / 73 | 87 / 84 | 75 / 74 | 64 / 56 |
| Flip, 3 prompts | 1 | 3 | 74 / 74 | 87 / 87 | 70 / 70 | 64 / 66 |

Sym with 3 prompts minus IT, right names: banking Qwen +0 [-3, 3], AF3 +2 [0, 4]; emotion Qwen +1 [-6, 8], AF3 -4 [-12, 2]. Wrong names: +51 to +67.
Control (Qwen Sym, three meaningless tags, no real names): banking 74, emotion 76. So most of the gain comes from voting over tags, not from adding the real names.
Caveats: three passes instead of one. Two of the three prompts hide the names, so robustness to wrong names is partly by design.

**Is voting better than plain Flip (one model, one prompt)?** Sym 3 prompts minus Flip, right names / wrong names [95% CI]:

| | Qwen | AF3 |
|---|---|---|
| Banking | +2 [0, 5] / -1 [-4, 2] | 0 [-3, 2] / 0 [-4, 3] |
| Emotion | +15 [6, 23] / +4 [-4, 12] | +2 [-3, 7] / -10 [-20, -1] |

So on banking voting adds nothing over Flip. On emotion the two backbones disagree. Do not present voting as the main fix.

**Was the recipe lucky on the test clips?** Picking the best recipe on a random half and scoring it on the other half (1000 splits) loses about 1 point on banking (Qwen 76/75 to 75/74, AF3 87/87 to 87/86) and 1 to 4 on emotion. The recipe picked is usually a Flip or Sym-symbols one, not Sym 3 prompts. A rerun on validation clips is therefore low priority; it would test new audio, not new tasks.

## 17. All four unseen tasks, no averaging [four_tasks.py]

Conflict test, all clips, follows name / follows definition (mean of 3 seeds, 1 run for pre-trained). The rest is other wrong answers.

| Task (clips) | Model | Pre-trained | IT | Sym | Flip |
|---|---|---|---|---|---|
| RAVDESS song, emotion (132) | Qwen | 70 / 7 | 74 / 6 | 29 / 50 | 7 / 69 |
| | AF3 | 55 / 21 | 71 / 3 | **42 / 23** | 4 / 66 |
| Skit-S2I (1393) | Qwen | 56 / 15 | 57 / 25 | 12 / 72 | 2 / 79 |
| | AF3 | 71 / 11 | 68 / 20 | 19 / 72 | 2 / 90 |
| MInDS French (106) | Qwen | 43 / 9 | 55 / 26 | 15 / 74 | 2 / 88 |
| | AF3 | 68 / 14 | 59 / 35 | 12 / 78 | 0 / 94 |
| MInDS Korean (119) | Qwen | 19 / 3 | 34 / 12 | 8 / 43 | 3 / 53 |
| | AF3 | 45 / 10 | 49 / 17 | 12 / 53 | 3 / 69 |

IT follows the name more in 8 of 8, Flip the definition in 8 of 8, Sym the definition in 7 of 8 (not AF3 on emotion; 1 of its 3 seeds does, 24 / 40).
Sym on Qwen emotion is not stable over seeds: 15 / 74, 46 / 40, 25 / 35.

Accuracy with correct names (IT, Sym, Flip): emotion Qwen 74, 61, 61, AF3 69, 62, 62; Skit 86, 81, 78 and 91, 92, 92; French 86, 87, 89 and 96, 94, 96; Korean 56, 50, 54 and 68, 68, 74.
The three banking tasks are one domain, and French and Korean share the same 14 classes and definitions, so there are two domains, not four.

## 18. Each strategy has its own failure, and splitting the clues at inference [two_clue_headroom.py, clue_views.py, clue_views_ci.py, missing_definition_per_task.py]

Average of the FOUR unseen tasks, names right / names wrong, 3 seeds.

| System | Passes | Qwen | AF3 |
|---|---|---|---|
| IT, normal prompt | 1 | 75.5 / 17.4 | 80.7 / 18.5 |
| Sym, normal prompt | 1 | 69.9 / 59.6 | 78.7 / 56.4 |
| Flip, normal prompt | 1 | 70.3 / 72.4 | 81.0 / 79.6 |
| Sym, vote (both, symbols, label1..N) | 3 | 75.7 / 72.8 | 81.2 / 76.9 |
| Sym, Dawid-Skene, same 3 | 3 | 75.9 / 75.2 | 81.7 / 78.9 |
| Sym, Dawid-Skene, plus names only | 4 | 75.2 / 75.4 | 80.9 / 78.1 |
| IT, Dawid-Skene, same 3 | 3 | 73.6 / 71.2 | 80.0 / 74.5 |

Dawid-Skene uses no correct answers, only agreement between the prompts over the unlabelled clips. Prior fixed in advance (diag 2, off 0.1), not tuned.
Sym DS 3 minus IT, right names: Qwen +0.4 [-2.7, 3.4], AF3 +1.0 [-1.8, 3.7]. So it MATCHES IT, it does not beat it. Minus Flip, right names: Qwen +5.6 [2.2, 9.2], AF3 +0.7 [-1.9, 3.2].
Dawid-Skene over plain vote: right names no difference, wrong names +2.4 [1.1, 3.9] and +2.0 [-1.2, 5.1].
Robustness to wrong names is partly by design (prompts that hide names); IT also gains it.

Headroom: one clue alone is right while the normal prompt is wrong. Qwen Sym on emotion: definition alone 21.7% of clips (either clue 86, normal prompt 61). Qwen Sym on Skit: name alone 8.0%. AF3 on Skit and French: about 1 to 3% in total or a little more, close to the ceiling.
Adding the names-only prompt does not help on average here, because these tasks have good definitions.

**Missing definition (Qwen, ONE seed, 19 Nov; the correct class keeps its name but loses its definition).** Emotion, Skit, French, Korean: IT 74, 71, 76, 41; Sym 63, 74, 74, 32; Flip 50, 35, 37, 13. So Flip fails when definitions are missing, IT when names are wrong. Needs 3 seeds, both models, and extra definitions removed so the bare line does not point to the answer (`--strip_extra_definitions`). Voting with name-hiding prompts should also fail here; not tested.

## 19. IT and Flip agreement: a reliability signal and a combining rule (user's idea) [agree_then_vote.py]

IT leans on names, Flip on definitions. If they give the same answer, take it. Average of four tasks, normal prompt for both:

| | Qwen | AF3 |
|---|---|---|
| Names right: clips where they agree / shared answer correct | 74 / 88 | 85 / 89 |
| Names wrong: clips where they agree | 18 | 20 (mixed prompts, see note) |

Agreement drops in every task (names right 61 to 96%, names wrong 8 to 34%), so low agreement over a set of unlabelled clips is a warning that names and definitions do not match. No correct answers needed.

What to do with the remaining clips (names right / names wrong, average of four tasks):

| Rule | Qwen | AF3 |
|---|---|---|
| Vote among Sym, Flip, IT (same as a plain 3-model vote) | 72.8 / 60.0 | 81.1 / 59.2 |
| Sym asked 3 ways | 76.4 / 72.2 | 81.6 / 77.2 |
| IT alone, for reference | 75.5 / 17.4 | 80.7 / 18.5 |

The second rule minus IT, right names: Qwen +0.9 [-1.1, 3.1], AF3 +0.8 [-1.1, 2.7]: no clear gain. Needs 3 models and 5 passes. IT names only + Flip symbols gives nearly the same (76.4 / 72.4 and 81.8 / 77.2).

**Is a shared answer safe on every task?** Names right, agree % / shared answer right % [agreement_control.py]:

| Pair | Model | Emotion | Skit | French | Korean |
|---|---|---|---|---|---|
| IT + Flip | Qwen | 68 / 86 [76, 94] | 80 / 93 [91, 95] | 89 / 95 [90, 99] | 61 / 77 [67, 86] |
| | AF3 | 74 / 79 [71, 87] | 93 / 97 [96, 98] | 96 / 99 [97, 100] | 79 / 83 [75, 90] |
| Control: IT + IT (other seed) | Qwen | 97 / 76 | 94 / 89 | 94 / 90 | 85 / 61 |
| | AF3 | 92 / 73 | 95 / 95 | 97 / 98 | 86 / 76 |

High on Skit and French, moderate on emotion and Korean. Above the IT + IT control in all 8 cases, but on fewer clips, which by itself raises the rate. IT + Sym is similar when names are right.
Names wrong (Qwen, same swapped names): IT + Flip 8 / 20, 26 / 89, 26 / 95, 12 / 58; IT + Sym 26 / 8, 37 / 63, 38 / 64, 18 / 42. On emotion a shared answer is not safe when names are wrong, but it is rare.

**Note, 29 Dec.** Models are now paired by seed. On Qwen, seed k of IT, Sym and Flip saw the same swapped names. On AF3 all nine runs saw different ones, so every AF3 number that combines different trained models under wrong names mixes prompts and is only indicative. Results for one checkpoint are not affected.

## 20. Per task with correct names, and clips split by IT and Flip agreement (user's idea) [split_by_agreement.py]

Accuracy, correct names, full definitions, 3 seeds. A = one Sym model, 3 prompts, vote. B = IT and Flip agree, else A.

| | Emotion | Skit | French | Korean | Mean |
|---|---|---|---|---|---|
| Qwen IT | 74.5 | 85.5 | 86.2 | 55.7 | 75.5 |
| Qwen A minus IT | +0.8 [-7, 7] | -4.2 [-6, -3] | +2.5 [-2, 7] | +1.7 [-4, 8] | +0.2 |
| Qwen B minus IT | -0.3 [-6, 5] | -2.2 [-4, -1] | +3.8 [1, 8] | +2.2 [-3, 8] | +0.9 |
| AF3 IT | 68.7 | 90.8 | 95.9 | 67.5 | 80.7 |
| AF3 A minus IT | -4.3 [-11, 3] | +1.2 [0, 2] | +1.3 [-2, 5] | +3.9 [-1, 9] | +0.5 |
| AF3 B minus IT | -3.5 [-9, 3] | +1.3 [1, 2] | +1.3 [-1, 4] | +4.2 [1, 9] | +0.8 |

A is higher than IT on 3 of 4 tasks in both models, but not the same three (loses Skit on Qwen, emotion on AF3), most gains are within the range of chance, and the losses are as large.

Split: share of clips | accuracy IT / Sym / Flip.

| | Emotion | Skit | French | Korean |
|---|---|---|---|---|
| Qwen, IT = Flip | 68% / 86, 81, 86 | 80% / 93, 90, 93 | 89% / 95, 93, 95 | 61% / 77, 70, 77 |
| Qwen, differ | 32% / **51**, 17, 8 | 20% / **55**, 44, 14 | 11% / 12, **44**, 35 | 39% / 23, 20, 20 |
| AF3, IT = Flip | 74% / 79, 75, 79 | 93% / 97, 97, 97 | 96% / 99, 96, 99 | 79% / 83, 79, 83 |
| AF3, differ | 26% / **39**, 24, 14 | 7% / 17, **33**, 29 | 4% / 29, 43, 36 | 21% / 8, 24, **38** |

With correct names, the clips where they differ show which strategy a task needs: IT on emotion (both models, all 6 seeds) and on Skit for Qwen; Sym or Flip on French, and on Skit and Korean for AF3. French has only about 11 and 4 such clips.
Caution on emotion: on Qwen, Sym x3 does as well as IT on these clips (50 vs 51), so the loss is from Sym reading the real names, not from definitions being useless. On AF3 it does not (25 vs 39).
Even a perfect choice between IT and Flip on these clips is right only 43 to 69% of the time.

## 21. Agreement rule on Skit, French and Korean, and why emotion should stay in the paper [three_tasks_rules.py]

Correct names, full definitions. Skit / French / Korean / mean, then mean minus IT [95% range], seeds above IT.

| Rule | Qwen | AF3 |
|---|---|---|
| IT alone | 85.5 / 86.2 / 55.7 / 75.8 | 90.8 / 95.9 / 67.5 / 84.8 |
| Sym alone | 81.3 / 87.4 / 50.1 / 73.0 | 91.8 / 93.7 / 67.8 / 84.4 |
| Flip alone | 77.5 / 88.7 / 54.3 / 73.5 | 91.7 / 96.2 / 73.7 / 87.2 |
| IT = Flip, else Sym | 83.4 / 89.6 / 54.3 / 75.8, -0.0 [-2.5, 2.2], 2/3 | 92.0 / 96.5 / 70.9 / 86.5, +1.7 [0.4, 3.2], 3/3 |
| IT = Flip, else Sym 3 prompts | 83.3 / 89.9 / 58.0 / 77.1, +1.3 [-0.7, 3.4], 3/3 | 92.2 / 97.2 / 71.7 / 87.0, +2.3 [0.8, 4.0], 3/3 |
| IT = Sym, else Flip | 83.0 / 89.0 / 54.3 / 75.5, -0.4 [-2.4, 1.6], 1/3 | 91.8 / 96.5 / 72.5 / 87.0, +2.2 [0.8, 3.9], 3/3 |

"IT = Sym, else Sym" is Sym alone by definition. The best single strategy differs (IT on Qwen, Flip on AF3); the rule with Sym 3 prompts is at or near the top in both: minus Flip Qwen +3.6 [1.5, 5.7], AF3 -0.2 [-1.8, 1.4].

Emotion: `happy`, `sad`, `angry`, `neutral` are also CREMA-D training names. Follows-name rate by correct class: Qwen before training happy, sad, angry 100, IT 100, so already there. AF3 before training sad 4, angry 79, IT 82, 100, so IT training raised it. `calm`, not in CREMA-D, 0 to 3 for both before training and IT. Fits the idea that known emotion words are followed most, does not prove it (12 to 24 clips per class).
But MInDS English is a training task and has the same 14 labels and definitions as French and Korean, so "the names were seen in training" would remove those two as well. Keep emotion and report it separately.

## 22. Method from the insight: definition expert, name expert, and a switch [stable_definition_switch.py]

IT is good at names, Sym at definitions. Ask Sym twice with names hidden (symbols, then label1..N; same definitions). Same answer twice = the definitions are clear, take it. Different = ask IT with the normal prompt. No correct answers needed; 2 models, 3 prompts.

Sym, names hidden, correct names for IT, 3 seeds:

| Task | Model | Stable clips | Right when stable | Not stable: better of the two definition prompts | Not stable: IT |
|---|---|---|---|---|---|
| Emotion | Qwen | 78% | 81 | 54 | 58 |
| | AF3 | 67% | 75 | 34 | 48 |
| Skit | Qwen | 84% | 86 | 36 | 64 |
| | AF3 | 86% | 98 | 48 | 51 |
| French | Qwen | 76% | 93 | 63 | 72 |
| | AF3 | 82% | 98 | 80 | 87 |
| Korean | Qwen | 69% | 70 | 23 | 38 |
| | AF3 | 68% | 76 | 65 | 57 |

Accuracy (emotion, Skit, French, Korean, mean), minus IT: Qwen 77.0, 82.4, 88.4, 60.2, 77.0, +1.5 [-0.6, 3.9], 3/3 seeds; AF3 65.9, 91.7, 96.2, 70.0, 81.0, +0.2 [-1.6, 2.2], 2/3. So the switch is a good signal, the accuracy gain is small and not clear when definitions are good.
On AF3 much of the instability is unreadable symbol answers (47% on Skit, 74% French, 39% Korean of the unstable clips), not unclear definitions.
Several variants were compared on the same test clips (all printed by the script). Deciding test: missing definitions (md_* runs). Risk: Sym may pick the same wrong defined class twice.
Prior work found in a quick search: Perceived Confidence Scoring (2502.07186) uses agreement over rewritten INPUTS as confidence; none found using agreement over label renamings to choose between a name-trained and a symbol-trained model. The symbol tuning paper (2305.08298) is reported to say small models can start treating relevant labels as arbitrary: check and cite, it is close to our "Sym flaw".

## 23. IT combines the two clues, Sym and Flip do not (correct names only) [does_it_combine.py, seed_std.py]

Gain = normal prompt (names + definitions) minus the best single clue (names only, symbols or label1..N, best chosen per task). Mean ± std over 3 seeds.

| | Emotion | Skit | French | Korean | Mean |
|---|---|---|---|---|---|
| Qwen IT | +2.5 | +3.9 | +5.0 | +11.8 | **+5.8 ± 1.4** |
| Qwen Sym | -15.9 | +0.6 | +0.6 | -5.3 | **-5.0 ± 1.2** |
| Qwen Flip | -8.1 | -2.6 | -1.6 | +3.6 | -2.1 ± 4.7 |
| AF3 IT | +0.5 | +1.6 | +3.5 | +7.0 | **+3.1 ± 0.7** |
| AF3 Sym | -0.8 | +0.6 | -1.3 | -3.9 | **-1.3 ± 3.6** |
| AF3 Flip | -1.5 | +0.5 | 0.0 | +1.7 | +0.2 ± 0.2 |

IT minus Sym, 95% over clips and seeds: Qwen +10.8 [6.6, 15.1], AF3 +4.5 [0.5, 8.8]; without emotion +8.3 and +5.6. IT gains on 8 of 8.
One clue only, mean of 4 tasks: names only IT 69.3 ± 0.6, Sym 64.4 ± 4.1 (Qwen), 74.2 ± 0.9, 74.9 ± 2.5 (AF3); label1..N IT 66.3 ± 2.4, Sym 69.5 ± 4.1 (Qwen), 73.7 ± 1.7, 79.6 ± 2.5 (AF3). So ability with one clue differs by up to about 6 points, trust (follows definition, wrong names) by 42 ± 6 and 38 ± 9.
Caveat: IT was trained on exactly this prompt (real names + definitions), Sym never saw real names, so part of this may be prompt familiarity.
Link to the method: Sym does not combine inside one prompt, so combine outside it: Sym 3 prompts 75.7 ± 0.6 and 81.2 ± 2.1 against Sym alone 69.9 ± 0.4 and 78.7 ± 3.3.

Methods minus IT, paired by seed: switch Qwen 1.2, 0.9, 2.4 (+1.5 ± 0.8), AF3 1.3, -0.9, 0.2 (+0.2 ± 1.1); IT = Flip else Sym 3 prompts +0.9 ± 0.6, +0.8 ± 0.8; Sym 3 prompts +0.2 ± 0.6, +0.5 ± 1.8.

## 24. MAIN RESULT: missing definitions, correct names (18 jobs, 29 Dec) [missing_definition.py, partial_definitions.py, missing_definition_methods.py]

Half of the classes have a name but no definition, the correct class always among them, same missing set per clip for every model. Mean of the four tasks ± std over 3 seeds.

| | All definitions | Half | None (names only) | Definitions only (label1..N) |
|---|---|---|---|---|
| Qwen IT | 75.5 ± 0.4 | 68.4 ± 0.6 | 69.3 ± 0.6 | 66.3 ± 2.4 |
| Qwen Sym | 69.9 ± 0.4 | 61.7 ± 3.6 | 64.4 ± 4.1 | 69.5 ± 4.1 |
| Qwen Flip | 70.3 ± 2.0 | **46.2 ± 7.2** | 61.5 ± 1.6 | 66.7 ± 4.9 |
| AF3 IT | 80.7 ± 0.4 | 75.2 ± 1.2 | 74.2 ± 0.9 | 73.7 ± 1.7 |
| AF3 Sym | 78.7 ± 3.3 | 72.7 ± 2.4 | 74.9 ± 2.5 | 79.6 ± 2.5 |
| AF3 Flip | 81.0 ± 0.2 | **60.5 ± 2.4** | 71.2 ± 1.4 | 79.4 ± 1.8 |

For Flip, half the definitions are WORSE than none: Qwen -15.3 [-22.6, -8.0], AF3 -10.7 [-14.7, -7.6]. Sym -2.8 [-4.8, -0.3], -2.1 [-3.6, -0.7]. IT -0.9 [-2.9, 1.0], +0.9 [-0.9, 2.7].
Flip's wrong answers go to classes that still have a definition 69% and 68% of the time (about 55% by chance); IT 57% and 53%, Sym 56% and 44%.
On AF3 the three look equal with the normal prompt (79 to 81) and differ by 15 points here.

**The inference methods fail here.** Missing definitions, Qwen / AF3: IT 68.4 / 75.2; switch 32.1 / 48.8; Sym 3 prompts 28.3 / 48.1; Sym 4 prompts 39.1 / 60.6; IT = Flip else Sym 3 prompts 52.7 / 66.7; 3-model vote 63.0 / 73.2. Reason: with names hidden, Sym picks the same wrong defined class twice on 26 to 66% of clips (right 0 to 22% of those). Do not claim voting or the switch as a method.
Vote of IT, Sym, IT names only: full +0.3 ± 0.2, +0.4 ± 0.1; missing +1.3 ± 0.6, +1.2 ± 0.7. Found after looking at many rules, tiny, not a claim.

Mixed training (Qwen, 1 seed) real names 57, 78, 86, 55 (69), symbols 72, label1..N 72: does not keep IT's gain with real names. DefCheck (3 seeds) about 73 with real names.
Caveat: the correct class is always undefined, which is the hard case. Next: vary how many are missing and do not always include the correct class.

Overlap: DG-ICL already reports the wrong-name test (IT keeps 21%, Sym 68%, Flip 100% of macro F1), so cite it and keep that part short. Symbol tuning (2305.08298, section 4) already reports -6.3 and -7.3 points for the 8B model with relevant labels, gains for larger ones.

## 25. A name the model knows, lost when other classes get definitions [known_name_lost.py]

Clips the same checkpoint gets right with names only. Then half of the classes get definitions, never the correct one. Still right (mean of tasks ± std over seeds), Qwen / AF3: IT 93 ± 1 / 97 ± 0, Sym 88 ± 3 / 95 ± 0, Flip 70 ± 11 / 82 ± 3. Per task Flip: 88, 76, 69, 46 / 89, 89, 82, 66 (emotion, Skit, French, Korean).
Lost answers that go to a class with a definition: Flip 80 / 75%, IT 68 / 49%, Sym 75 / 37% (chance about 55; IT and Sym lose few clips).

## Scoring fix, 29 Dec

`parse()` missed answers such as `cardIssues` for `card_issues`. Fixed; all numbers above use the fix. It mainly raises Qwen Sym on MInDS French with real names (77 to 87).

## Folders

`run_scripts/`: launch and HF upload scripts for the 29 Dec inference runs. `fresh_eyes/`: independent re-analysis (list position). `exploration/`: early one-off checks, written before the scoring fix and not maintained. Metrics and logs are in the private HF backup.

## Closest prior work

arXiv 2611.09457 (text): fine-tuning on original names strengthens the original mapping over reassigned definitions. It separates invalid outputs.
It does not compare IT, symbol and flipped training, and does not cover audio. arXiv 2611.28929 (DG-ICL) reports the renaming and counterfactual scores.

**Voting fix, 29 Dec (later).** `vote()` in best_of_both.py counted a clip with no valid answer as class 0. Now it counts as wrong. Only AF3 Sym with names shown changed on banking (86 to 84); one emotion cell moved by 1.
