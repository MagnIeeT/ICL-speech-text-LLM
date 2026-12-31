#!/usr/bin/env bash
#SBATCH --job-name=icl-setup
#SBATCH --partition=ada             # any node with internet works; no GPU is requested
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=%x_%j.out
# Runs setup.sh as a job, because the login node must not be used for work. Submit from this folder:
#   BACKUP_REPO=... DATA_REPO=... SCRATCH_DIR=... sbatch setup.sbatch
set -euo pipefail
bash "$HOME/ICL-speech-text-LLM/hpc/kiac/setup.sh"
