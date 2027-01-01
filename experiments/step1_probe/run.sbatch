#!/usr/bin/env bash
#SBATCH --job-name=step1_probe
#SBATCH --partition=ada
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=%x_%j.out
# Part A for Qwen2-Audio, run 1: IT, Sym, pre-trained, then the probes. Submit from this folder.
#   LIMIT=4 sbatch run.sbatch     test run, 4 clips per split, no probes
#   sbatch run.sbatch             all clips
set -euo pipefail
cd "$HOME/ICL-speech-text-LLM"
set -a; source .env; set +a
eval "$("$HOME/miniconda3/bin/conda" shell.bash hook)"
export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-}"
conda activate qwen
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}" TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
LIMIT="${LIMIT:-0}"
MAPS="$BASE_OUTPUT_DIR/symbol_maps"
DAY="$(date +%F)"
STATES="$(dirname "$BASE_DATA_DIR")/states/step1"; [[ $LIMIT == 0 ]] || STATES+="_test"      # several GB, stays on scratch

save() {
  echo "== $(date +%T) $1"
  python experiments/step1_probe/save_states.py --name "$1" --checkpoint "$2" --maps "$MAPS/fixed_draw1.json,$MAPS/fixed_draw2.json" --out "$STATES" --limit "$LIMIT"
}
save qa_IT_s1  "$CHECKPOINT_DIR/2026-08-23/004932_qa_h-cr-m14en_nosym/lora_epoch3_periodic.pt"
save qa_Sym_s1 "$CHECKPOINT_DIR/2026-08-23/003002_qa_h-cr-m14en_dpi_ha/lora_epoch3_periodic.pt"
save qa_base   ""
[[ $LIMIT == 0 ]] || { echo "test run finished"; exit 0; }

echo "== $(date +%T) probes"
OUT="$METRICS_DIR/$DAY/step1_probe"; mkdir -p "$OUT"
python experiments/step1_probe/probe.py "$STATES" "$OUT/step1_probe.json" qa_IT_s1 qa_Sym_s1 qa_base
cp "$STATES"/qa_*.json "$OUT/"                        # answers, without the states
python hpc/sync_results.py push "$BASE_OUTPUT_DIR"    # to the private Hugging Face repo
echo "== $(date +%T) finished"
