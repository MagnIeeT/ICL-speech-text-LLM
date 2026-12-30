# KIAC runs (batch 1)

Nothing here submits by itself. The real `.env` is written to the project root by `setup.sh` and is git-ignored. Commands use the KIAC login as `$KIAC` (user@host).

## 1. Setup (everything comes from git and Hugging Face)
    git clone -b chapter-2 https://github.com/MagnIeeT/ICL-speech-text-LLM.git
    cd ICL-speech-text-LLM/hpc/kiac
    pip install --user huggingface_hub && hf auth login
    export BACKUP_REPO=<private checkpoint repo> DATA_REPO=<private data repo>
    # if home is small: export HF_HOME=<scratch>/hf DATA_DIR=<scratch>/data
    bash setup.sh                  # test sets only; for training use: DATA_SET=train bash setup.sh
    bash get_data.sh check         # what is present and what is missing

`setup.sh` writes `.env`, creates both conda environments and downloads the test sets, symbol maps, three checkpoints and both base models.

**Datasets that are not in the backup** (not used in the paper; download them only when an experiment needs them):

| Dataset | How to rebuild |
|---|---|
| VoxCeleb, VoxPopuli | `utils/generate_fewshots.py` (loads SLUE from Hugging Face) |
| MELD | download the original data; the script that converted it is not in the repo and has to be written again; then `utils/generate_fewshots.py` |
| Speech Commands | download the original data; the conversion script is not in the repo either |
| SPRSound, HeySQuAD | download the original data, then `utils/process_sprsound.py`, `utils/process_heysquad.py` |

## 2. Partition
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
