#!/usr/bin/env bash
#SBATCH --job-name=icl-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out
#SBATCH --partition=ada             # 48 GB GPUs, limit 48 h. Others: see README
# submit.sh passes the runs in RUN_LIST: "VAR=value VAR=value ...;" for each run. They go one after another through the
# same launcher as on the old server. A failed run does not stop the others, but the job then ends as failed.
set -euo pipefail
export _NOHUP_LAUNCHED=1            # stops the launcher from going to the background
export DEVICE=cuda:0
cd "$HOME/ICL-speech-text-LLM"
IFS=';' read -ra runs <<< "${RUN_LIST:?set by submit.sh}"
failed=0
for run in "${runs[@]}"; do
  read -ra settings <<< "$run"
  echo "== $(date '+%H:%M:%S') ${settings[0]}"
  env "${settings[@]}" bash hpc/submit_symbol_inference_test.sh || { echo "FAILED: ${settings[0]}" >&2; failed=1; }
done
echo "== $(date '+%H:%M:%S') all runs of this job ended, failed=$failed"
exit $failed
