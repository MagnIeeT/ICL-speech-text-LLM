# KIAC runs (batch 1)

Nothing here submits by itself. The real `.env` is written to the project root by `setup.sh` and is git-ignored. Commands use the KIAC login as `$KIAC` (user@host).

## 1. Setup (everything comes from git and Hugging Face)
    git clone -b chapter-2 https://github.com/MagnIeeT/ICL-speech-text-LLM.git
    pip install huggingface_hub && hf auth login      # in the conda base environment; token needs access to both repos
    cd ICL-speech-text-LLM/hpc/kiac
    BACKUP_REPO=<private checkpoint repo> DATA_REPO=<private data repo> SCRATCH_DIR=<own scratch folder> sbatch setup.sbatch

The job (`setup.sbatch` runs `setup.sh`, no GPU) writes `.env`, downloads the test sets, symbol maps, three checkpoints and both base models, creates the conda environments `qwen` and `flamingo`, and checks that the code and both models load. The log `icl-setup_<job>.out` ends with `SETUP FINISHED` or `SETUP FAILED`. If it fails, submit it again: finished steps are skipped. Add `DATA_SET=train` for the training data.

| Where | What |
|---|---|
| scratch | base models (51 GB), data, package caches (`cache/` can be deleted after setup) |
| home | code, conda environments, checkpoints, results, Hugging Face token |

**Datasets that are not in the backup** (not used in the paper; download them only when an experiment needs them):

| Dataset | How to rebuild |
|---|---|
| VoxCeleb, VoxPopuli | `utils/generate_fewshots.py` (loads SLUE from Hugging Face) |
| MELD | download the original data; the script that converted it is not in the repo and has to be written again; then `utils/generate_fewshots.py` |
| Speech Commands | download the original data; the conversion script is not in the repo either |
| SPRSound, HeySQuAD | download the original data, then `utils/process_sprsound.py`, `utils/process_heysquad.py` |

## 2. Partition and cluster rules
`job.sbatch` uses `ada`. From the KIAC user manual and `sinfo` (31 Dec 2026):

| Partition | GPU nodes | Limit |
|---|---|---|
| `ada` | cn7 to cn9, ADA6000 48 GB | 48 h |
| `long` | cn1, cn4 | 48 h |
| `short` | cn2, cn5 | 24 h |
| `medium` | cn3 | 24 h |
| `a100` | cn6, 80 GB | 24 h |
| `h200` | cn10, 140 GB, needs `--account=<group>` | 24 h |

- The login node is only for login, files and submitting. No jobs, scripts or workloads there, and no VS Code or other remote IDE.
- The manual gives 100 GB in home and 300 GB in scratch, and elsewhere 200 GB per user. Keep models and data in scratch.
- No backup on the cluster: results are uploaded by the jobs (section 4).
- Accounts are blocked after 90 days without use, and deleted after 90 more.

## 3. Test, then submit (ask before submitting)
    bash submit.sh smoke   # 8 clips per task, one Qwen and one AF3 job
    bash submit.sh batch1  # 14 jobs; at most 4 fit in the queue (2 run at a time), so repeat it until all are in
    squeue --me

## Batch 1
| Runs | Prompts |
|---|---|
| Pre-trained Qwen2-Audio and AF3 | half the definitions |
| AF3 Flip runs 1 and 3, Qwen IT run 3, all at epoch 5 | half; names only; normal + symbols + label1..N; wrong names |

On the old server one prompt took 14 to 27 minutes, so batch 1 is about 6 to 7 GPU hours in total, less in wall time if jobs run in parallel.

Wrong names use permutation seed 2, as in the Qwen runs of 29 Dec. The old AF3 runs used a different permutation in each run, so the AF3 numbers for wrong names change with both the epoch and the permutation.

## 4. Results and code sync
- **Cluster to Hugging Face:** every inference job uploads its metrics and logs when it ends, also after an error (`hpc/sync_results.py push`). Anything an earlier job could not upload is included. Training uploads each epoch and its log (`hpc/hf_backup.py`).
- **Hugging Face to the Mac:** `hpc/daily_mac.sh` once a day, predictions and scores only. Logs stay on Hugging Face. It needs no VPN. It never deletes, and reports files that differ instead of overwriting them.
- **Code:** changed on the Mac, pushed to git. `submit.sh` pulls before it submits and stops if code was edited on the cluster. The job log records the commit. `daily_mac.sh` reports work that is not committed or not pushed, but never commits by itself.
- If compute nodes have no internet, uploads fail and the files stay on the cluster. Then copy them by hand:

      rsync -av $KIAC:training/symbol_training/metrics/ <backup folder>/training/symbol_training/metrics/
      rsync -av $KIAC:training/symbol_training/logs_inference/ <backup folder>/training/symbol_training/logs_inference/
