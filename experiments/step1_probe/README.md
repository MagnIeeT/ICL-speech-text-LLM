# Step 1, Part A: is the right class inside the model when its answer is wrong?

| File | What it does | Needs |
|---|---|---|
| `save_states.py` | Asks the model about each MInDS clip, saves its answer and the hidden states before the answer | GPU |
| `probe.py` | Trains one small classifier per layer on English, tests it on French and Korean | CPU |
| `shift.py` | Extra: how far the states of two models differ at each layer | CPU |
| `run.sbatch` | Runs both for Qwen2-Audio run 1: IT, Sym, pre-trained | Slurm |

Before the first run on the cluster: `bash hpc/kiac/get_data.sh minds` and the two checkpoints named in `run.sbatch`.
States stay on scratch. Answers and probe results go to `metrics/<date>/step1_probe/`.
