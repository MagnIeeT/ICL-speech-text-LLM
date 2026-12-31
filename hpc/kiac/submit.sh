#!/usr/bin/env bash
# Usage: submit.sh smoke | check | batch1        DRY=1 prints the jobs without submitting them
# KIAC allows 4 jobs per user in the queue, 2 running. So the runs are shared out over JOBS Slurm jobs (default 2),
# and each job does its runs one after another. Full runs that are finished or already in the queue are skipped.
set -euo pipefail
cd "$(dirname "$0")"
C="$HOME/training/symbol_training/checkpoints"
M="$HOME/training/symbol_training/symbol_maps"
MAPS="$M/fixed_draw1.json,$M/generic_shuf1.json"
AF1="$C/2026-08-29/003509_af_h-cr-m14en_nosym_swap_per_instance/lora_epoch5_final.pt"
AF3="$C/2026-08-29/003530_af_h-cr-m14en_nosym_swap_per_instance/lora_epoch5_final.pt"
QA3="$C/2026-08-28/235131_qa_h-cr-m14en_nosym/lora_epoch5_final.pt"
NAMES=(); RUNS=(); QUEUED=""
N="${N:-0}"                         # clips per task, 0 = all

job() {  # name model checkpoint(or base) VAR=value...
  local name=$1 model=$2 ck=$3; shift 3
  local v=(RUN_NAME="$name" MODEL_TYPE="$model" MAX_VAL_SAMPLES="$N" SPLIT=test INPUT_MODE=speech_only
           DATASET_TYPE=ravdess_song-skit_s2i-minds14_fr-minds14_ko "$@")
  if [[ $ck == base ]]; then v+=(UNTRAINED=true); else
    [[ -f $ck || ${DRY:-0} == 1 ]] || { echo "missing checkpoint: $ck" >&2; exit 1; }
    v+=(CHECKPOINT_PATH="$ck"); fi
  if [[ ${DRY:-0} != 1 && $N == 0 ]]; then
    if grep -qwF -- "$name" <<< "$QUEUED"; then echo "in the queue: $name"; return; fi
    if compgen -G "$HOME/training/symbol_training/metrics/*/$name/${name}_m.json" > /dev/null; then echo "finished: $name"; return; fi
  fi
  NAMES+=("$name"); RUNS+=("${v[*]}")            # no value contains a space or a semicolon
}
submit() {  # share the collected runs out over the jobs
  local jobs=${JOBS:-2} i j list names
  for ((j = 0; j < jobs; j++)); do
    list=""; names=""
    for ((i = j; i < ${#RUNS[@]}; i += jobs)); do list+="${RUNS[i]};"; names+="${NAMES[i]} "; done
    [[ -n $list ]] || continue
    if [[ ${DRY:-0} == 1 ]]; then echo "job $((j + 1)):"; tr ';' '\n' <<< "${list%;}"; else
      RUN_LIST="$list" sbatch --export=ALL --job-name="$1_$((j + 1))" --comment="$names" job.sbatch; echo "  $names"; fi
  done
}
half()   { job "$1" "$2" "$3" VALIDATION_MODES=original STRIP_GOLD_DEFINITION=true STRIP_EXTRA_DEFINITIONS=-1; }
names()  { job "$1" "$2" "$3" VALIDATION_MODES=original NO_LEGEND=true; }
naming() { job "$1" "$2" "$3" VALIDATION_MODES=original,fixed SYMBOL_MAP_FILE="$MAPS"; }
normal() { job "$1" "$2" "$3" VALIDATION_MODES=original; }
wrong()  { job "$1" "$2" "$3" VALIDATION_MODES=flipped VAL_FLIP_SEED=2; }

# Code comes only from git: get the newest version before submitting, stop if it was edited here.
if [[ ${DRY:-0} != 1 ]]; then
  [[ -z "$(git status --porcelain -uno)" ]] || { echo "code was changed on the cluster; commit or undo it first" >&2; exit 1; }
  before="$(git rev-parse HEAD)"; git pull -q --ff-only
  if [[ "$(git rev-parse HEAD)" != "$before" ]]; then exec bash submit.sh "$@"; fi   # this file may have changed too
  export GIT_COMMIT="$(git rev-parse HEAD)"      # for the job log: not every compute node has git
  QUEUED="$(squeue --me -h -o "%j %k")"
fi

case "${1:-}" in
  smoke)
    N=8; half smoke_qa_base qwen base; half smoke_af_Flip_s1_e5 flamingo "$AF1" ;;
  check)  # repeats two runs of the old server, to see if this cluster gives the same answers
    normal ck_af_Flip_s1_e2 flamingo "${AF1/epoch5_final/epoch2_periodic}"
    normal ck_qa_IT_s3_e3 qwen "${QA3/epoch5_final/epoch3_periodic}" ;;
  batch1)
    half  md_af_Flip_s1_e5 flamingo "$AF1"; half  md_af_Flip_s3_e5 flamingo "$AF3"
    names no_af_Flip_s1_e5 flamingo "$AF1"; names no_af_Flip_s3_e5 flamingo "$AF3"
    half  md_qa_base qwen base;             half  md_af_base flamingo base
    naming fl_af_s1_e5 flamingo "$AF1";     naming fl_af_s3_e5 flamingo "$AF3"
    wrong cf_af_Flip_s1_e5 flamingo "$AF1"; wrong cf_af_Flip_s3_e5 flamingo "$AF3"
    half  md_qa_IT_s3_e5 qwen "$QA3";       names no_qa_IT_s3_e5 qwen "$QA3"
    naming nt_qa_IT_s3_e5 qwen "$QA3";      wrong cf_qa_IT_s3_e5 qwen "$QA3" ;;
  *) echo "usage: submit.sh smoke|check|batch1" >&2; exit 1 ;;
esac
[[ ${#RUNS[@]} -gt 0 ]] || { echo "nothing left to submit"; exit 0; }
submit "$1"
