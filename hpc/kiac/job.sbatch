#!/usr/bin/env bash
#SBATCH --job-name=icl-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=%x_%j.out
#SBATCH --partition=ada             # 48 GB GPUs, limit 48 h. Others: see README
# Settings arrive as environment variables from submit.sh. Runs the same launcher as on the old server, in the foreground.
set -euo pipefail
export _NOHUP_LAUNCHED=1            # stops the launcher from going to the background
export DEVICE=cuda:0
cd "$HOME/ICL-speech-text-LLM"
bash hpc/submit_symbol_inference_test.sh
