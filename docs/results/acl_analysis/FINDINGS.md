# What we found, in simple words (29 Dec 2026)

Full numbers, ranges and every test: `README.md` (section numbers below). Scores are % correct, average of four unseen tasks (RAVDESS song emotion, Skit-S2I, MInDS French, MInDS Korean), 3 seeds, Qwen2-Audio / Audio Flamingo 3.

## The question
On a new task the prompt gives label names and definitions. IT trains with real names, Sym with random symbols, Flip with swapped names. What does each one teach, and is one enough?

## Main reading: each strategy teaches a different belief about names
| Strategy | Names in training | Belief it seems to learn | What it does |
|---|---|---|---|
| IT | always right | names are reliable | uses the name first, adds the definition |
| Sym | carry no meaning | names say nothing | uses the definition, falls back to the name if there is none |
| Flip | always wrong | names mislead | uses the definitions, often ignores a name it knows |

This is our interpretation. The results fit it, they do not prove what happens inside the model.

## Evidence
1. **The skills are similar.** Names only: IT 69 / 74, Sym 64 / 75, Flip 62 / 71. Definitions only (label1..N): 66 / 74, 69 / 80, 67 / 79. All are above the pre-trained models (53 / 63 and 52 / 59). (sections 14, 23)
2. **What they trust is very different.** Wrong-name test, follows the definition: IT 17 / 18, Sym 60 / 56, Flip 72 / 80. DG-ICL already has this test, so cite it and keep it short. (17, 18)
3. **IT combines the two clues, Sym does not.** Both clues minus the best single clue: IT +5.8 ± 1.4 / +3.1 ± 0.7, Sym -5.0 ± 1.2 / -1.3 ± 3.6, Flip -2.1 ± 4.7 / +0.2 ± 0.2. (23)
4. **Flip breaks when definitions are incomplete, with correct names.** All definitions, half, none: IT 75, 68, 69 / 81, 75, 74. Sym 70, 62, 64 / 79, 73, 75. Flip 70, **46**, 62 / 81, **61**, 71. For Flip, half is worse than none. (24)
5. **It forgets nothing, it stops looking.** On clips the same model gets right from the name alone, adding definitions for other classes keeps IT right on 93 / 97, Sym 88 / 95, Flip 70 / 82. Flip's lost answers go to a class with a definition 80 / 75% of the time (chance about 55). (25)
6. **Normal accuracy hides all this.** With the normal prompt AF3 scores 81, 79, 81 for IT, Sym, Flip.

## Tried and dropped
- Voting over prompts, and "Sym twice, else IT": fine with full definitions, fail badly when definitions are missing (28 to 32 on Qwen against 68 for IT). (18, 22, 24)
- IT = Flip agreement: a shared answer is more often right, but not safe on every task and no clear gain over IT. (19 to 21)
- Mixed training as our method: not novel. Qwen Mixed (1 seed) gets 69 with real names against 75 for IT, 72 to 73 with meaningless names. Use it as evidence that the obvious fix is not enough. (24)

## Weak points
- In the missing-definition test the correct class is always one of those without a definition. Next step: a sweep (25, 50, 75% missing, chosen at random). Not run.
- Two domains only: banking and emotion. French and Korean share labels and definitions with the MInDS English training task.
- IT was trained on exactly the normal prompt, so part of finding 3 may be prompt familiarity.
- Emotion behaves differently: Qwen Sym is misled by the real name `sad`.

## Closest prior work
Symbol tuning (2305.08298): the 8B model loses 6 to 7 points when useful label names are given. Label audit (2611.09457): models rarely follow reassigned definitions. Memory against prompt (2510.02370). DG-ICL (own paper, 2611.28929): wrong-name test.

## Where things are
- Scripts and these notes: `docs/results/acl_analysis`, branch `chapter-2`.
- Predictions, metrics, logs: private Hugging Face backup, `metrics/2026-12-29` and `logs_inference/2026-12-29`.
