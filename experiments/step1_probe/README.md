# Step 1: is the right class inside the model when its answer is wrong?

| File | What it does | Needs |
|---|---|---|
| `save_states.py` | Asks the model about each MInDS clip, saves its answer and the hidden states before the answer | GPU |
| `probe.py` | Part A: trains one small classifier per layer on English, tests it on French and Korean | CPU |
| `patch.py` | Part B: copies the state of the strong prompt into the weak one and sees if the answer changes | GPU |
| `copy_tokens.py` | Part B with all tokens after the class list (audio and closing tokens), on the clips of `patch.py` | GPU |
| `steer.py` | Changes the model's state towards a teacher, learned on English: one average shift, or a small map; each with a control | GPU |
| `steer_summary.py` | Steering in numbers, with the setting chosen on English | CPU |
| `map_check.py` | Can a small map learned on English predict the teacher's state from the model's state? | CPU |
| `lists_check.py` | Does that map learn the symbols of its training lists? One list against two, same number of pairs | CPU |
| `shuffled_states.py` | Answers and states when every clip gets its own shuffle of the same 14 symbols; checks every prompt | GPU |
| `symbol_probe.py` | Does the state hold the right symbol? Probe trained on English, tested on French and Korean | CPU |
| `shuffled_summary.py` | Symbol probe on wrong answers with intervals; does a clip flip when only its symbols change, and does a vote over lists help? | CPU |
| `patch_summary.py` | Part B in numbers: % right per layer and donor, next to the probe on the same clips | CPU |
| `tokens_summary.py` | Summary of `copy_tokens.py`, and how the answers depend on the symbol set, per class | CPU |
| `scoring.py` | Which class an answer names, same rules as the first paper | |
| `shift.py` | Extra: how far the states of two models differ at each layer | CPU |
| `run.sbatch` | Runs these for Qwen2-Audio, see the examples at its top | Slurm |

Before the first run on the cluster: `bash hpc/kiac/get_data.sh minds` and the checkpoints named in `run.sbatch`.
States stay on scratch. Answers and results go to `metrics/<date>/step1_probe/`.
