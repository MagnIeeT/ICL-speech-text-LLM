#!/usr/bin/env bash
#SBATCH --job-name=step1
#SBATCH --partition=ada
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=%x_%j.out
# Qwen2-Audio. Each argument is one action, they run one after another. Submit from this folder, split over two jobs when GPUs are free.
#   save MODEL [labels]     answers and hidden states with regular names and symbols, or with label1..N
#   patch MODEL WEAK [STRONG [FROM]]   Part B, needs the saved states: copy from prompt STRONG (default names) of model FROM
#                               (default the same) into prompt WEAK of MODEL.
#                               Prompts: names, symbols1, symbols2, labels1
#   tokens MODEL WEAK STRONG CLIPS     Part B with all tokens after the class list. CLIPS: result of an earlier patch run, below METRICS_DIR
#   steer MODEL TEACHER PROMPT LAYERS [KINDS]  change the state of MODEL towards TEACHER, needs the saved states of both. LAYERS such as 12,15.
#                               KINDS: average,random (default) or map,mixed
#   shuffled MODEL          answers and states with the same 14 symbols, shuffled for every clip
#   symbolprobe MODEL ...   probe for the symbol on those states, CPU only
#   probe MODEL MODEL ...   Part A for all saved prompts, CPU only: add --gres=none
# Example: sbatch run.sbatch "save qa_IT_s1 labels" "patch qa_IT_s1 symbols1"        LIMIT=4 in front = test run
set -euo pipefail
cd "$HOME/ICL-speech-text-LLM"
set -a; source .env; set +a
eval "$("$HOME/miniconda3/bin/conda" shell.bash hook)"
export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-}"
conda activate qwen
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}" TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
LIMIT="${LIMIT:-0}"; HERE=experiments/step1_probe
MAPS="$BASE_OUTPUT_DIR/symbol_maps"
STATES="$(dirname "$BASE_DATA_DIR")/states/step1"                     # several GB, stays on scratch
OUT="$METRICS_DIR/$(date +%F)/step1_probe"; SAVE="$STATES"
if [[ $LIMIT != 0 ]]; then SAVE+="_test"; OUT="$SAVE"; fi             # a test run never touches the real files
mkdir -p "$OUT"

checkpoint() {
  case $1 in
    qa_base)   echo "" ;;
    qa_IT_s1)  echo "$CHECKPOINT_DIR/2026-08-23/004932_qa_h-cr-m14en_nosym/lora_epoch3_periodic.pt" ;;
    qa_Sym_s1) echo "$CHECKPOINT_DIR/2026-08-23/003002_qa_h-cr-m14en_dpi_ha/lora_epoch3_periodic.pt" ;;
    *) echo "unknown model: $1" >&2; return 1 ;;
  esac
}
save() {
  local ck name=$1 prompts=names,symbols1,symbols2; ck="$(checkpoint "$1")"
  if [[ ${2:-} == labels ]]; then name+=_labels; prompts=labels1,labels2; fi
  python $HERE/save_states.py --name "$name" --checkpoint "$ck" --maps "$MAPS" --prompts $prompts --out "$SAVE" --limit "$LIMIT"
  if [[ $LIMIT == 0 ]]; then cp "$SAVE/$name.json" "$OUT/"; fi        # answers, without the states
}
patch() {
  local ck; ck="$(checkpoint "$1")"
  python $HERE/patch.py --name "$1" --checkpoint "$ck" --maps "$MAPS" --states "$STATES" --prompt "$2" --source "${3:-names}" --source-name "${4:-$1}" --out "$OUT/patch_${4:-$1}_${3:-names}_to_$1_$2.json" --limit "$LIMIT"
}
tokens() {
  local ck; ck="$(checkpoint "$1")"
  python $HERE/copy_tokens.py --name "$1" --checkpoint "$ck" --maps "$MAPS" --prompt "$2" --source "$3" --clips "$METRICS_DIR/$4" --out "$OUT/tokens_$1_$3_to_$2.json" --limit "$LIMIT"
}
steer() {
  local ck; ck="$(checkpoint "$1")"
  python $HERE/steer.py --name "$1" --teacher "$2" --checkpoint "$ck" --maps "$MAPS" --states "$STATES" --prompt "$3" --layers "$4" --kinds "${5:-average,random}" --out "$OUT/steer_$1_to_$2_$3_${5:-average,random}_layers${4//,/-}.json" --limit "$LIMIT"
}
shuffled() {
  local ck; ck="$(checkpoint "$1")"
  python $HERE/shuffled_states.py --name "$1" --checkpoint "$ck" --maps "$MAPS" --out "$SAVE/shuffled" --limit "$LIMIT"
  if [[ $LIMIT == 0 ]]; then cp "$SAVE/shuffled/$1.json" "$OUT/shuffled_$1.json"; fi
}
symbolprobe() { python $HERE/symbol_probe.py "$SAVE/shuffled" "$OUT/symbol_probe_$(IFS=-; echo "$*").json" "$@"; }
probe() { python $HERE/probe.py "$STATES" "$OUT/step1_probe.json" "$@"; }

for action in "$@"; do
  echo "== $(date +%T) $action"
  read -ra words <<< "$action"
  case ${words[0]} in save|patch|tokens|steer|shuffled|symbolprobe|probe) "${words[@]}" ;; *) echo "unknown action: $action" >&2; exit 1 ;; esac
done
[[ $LIMIT != 0 ]] || python hpc/sync_results.py push "$BASE_OUTPUT_DIR"     # to the private Hugging Face repo
echo "== $(date +%T) finished"
