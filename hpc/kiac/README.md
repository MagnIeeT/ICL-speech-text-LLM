# KIAC runs (batch 1)

Nothing here submits by itself. The real `.env` is written to the project root by `setup.sh` and is git-ignored. Commands use the KIAC login as `$KIAC` (user@host).

## 1. Code from git, data from the Mac
On KIAC, in the home folder:

    git clone -b chapter-2 https://github.com/MagnIeeT/ICL-speech-text-LLM.git

On the Mac, for what is not in git (test sets, symbol maps, conda files; about 250 MB):

    export KIAC=<user>@<host>
    bash hpc/kiac/push_to_kiac.sh

## 2. On KIAC
    cd ~/ICL-speech-text-LLM/hpc/kiac
    export BACKUP_REPO=<private backup repo>
    hf auth login          # needs `pip install --user huggingface_hub`; the checkpoint repo is private
    bash setup.sh          # environments, .env, 3 checkpoints (about 220 MB), both base models
Then set the partition and GPU lines at the top of `job.sbatch` (`sinfo` lists the partitions).

## 3. Test, then submit (ask before submitting)
    bash submit.sh smoke   # 8 clips per task, one Qwen and one AF3 job
    bash submit.sh batch1  # 14 jobs
    squeue --me

## Batch 1
| Runs | Prompts |
|---|---|
| Pre-trained Qwen2-Audio and AF3 | half the definitions |
| AF3 Flip runs 1 and 3, Qwen IT run 3, all at epoch 5 | half; names only; normal + symbols + label1..N; wrong names |

On the old server one prompt took 14 to 27 minutes, so batch 1 is about 6 to 7 GPU hours in total, less in wall time if jobs run in parallel.

Wrong names use permutation seed 2, as in the Qwen runs of 29 Dec. The old AF3 runs used a different permutation in each run, so the AF3 numbers for wrong names change with both the epoch and the permutation.

## 4. Copy the results back to the Mac
    rsync -av $KIAC:training/symbol_training/metrics/ <backup folder>/training/symbol_training/metrics/
    rsync -av $KIAC:training/symbol_training/logs_inference/ <backup folder>/training/symbol_training/logs_inference/
