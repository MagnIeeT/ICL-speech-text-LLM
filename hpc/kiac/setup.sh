#!/usr/bin/env bash
# Run once on a new cluster (written for KIAC). Can be repeated: finished steps are skipped.
set -euo pipefail
cd "$(dirname "$0")"
: "${BACKUP_REPO:?set BACKUP_REPO to the private Hugging Face checkpoint repo}"
: "${DATA_REPO:?set DATA_REPO to the private Hugging Face data repo}"
export DATA_DIR="${DATA_DIR:-$HOME/data}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"   # set to a scratch path first if home is small

ENV_FILE="$(cd ../.. && pwd)/.env"
[[ -f "$ENV_FILE" ]] && cp "$ENV_FILE" "$ENV_FILE.old"
cat > "$ENV_FILE" <<EOF
PROJECT_ROOT=$(cd ../.. && pwd)
BASE_DATA_DIR=$DATA_DIR
BASE_OUTPUT_DIR=$HOME/training/symbol_training
QWEN_MODEL_NAME=Qwen/Qwen2-Audio-7B-Instruct
FLAMINGO_MODEL_NAME=nvidia/audio-flamingo-3-hf
HF_HOME=$HF_HOME
TRANSFORMERS_CACHE=$HF_HOME
HF_BACKUP_REPO=$BACKUP_REPO
EOF
# paths of the seven tasks: NAME_{TRAIN,VAL,TEST}_{PATH,LOOKUP}
for t in HVB=asapp/slue-phase-2_hvb CREMAD=cremad RAVDESS_SONG=ravdess_song SKIT_S2I=skit_s2i \
         MINDS14_EN=minds14_en MINDS14_FR=minds14_fr MINDS14_KO=minds14_ko; do
  for s in TRAIN=train VAL=validation TEST=test; do
    echo "${t%%=*}_${s%%=*}_PATH=$DATA_DIR/${t#*=}_${s#*=}_5fewshots"
    case $t in HVB=*|CREMAD=*|RAVDESS_SONG=*) echo "${t%%=*}_${s%%=*}_LOOKUP=$DATA_DIR/${t#*=}_${s#*=}_audio_lookup" ;; esac
  done
done >> "$ENV_FILE"

for e in qwen flamingo; do
  conda env list | grep -qE "^$e " || conda env create -f "$e.yml"
done

bash get_data.sh "${DATA_SET:-test}"      # DATA_SET=train also gets the training data
hf download "$BACKUP_REPO" --local-dir "$HOME/training/symbol_training" --include "symbol_maps/*" \
  --include "checkpoints/2026-08-28/235131_qa_h-cr-m14en_nosym/lora_epoch5_final.pt" \
  --include "checkpoints/2026-08-29/003509_af_h-cr-m14en_nosym_swap_per_instance/lora_epoch5_final.pt" \
  --include "checkpoints/2026-08-29/003530_af_h-cr-m14en_nosym_swap_per_instance/lora_epoch5_final.pt"
# TRANSFORMERS_CACHE equals HF_HOME in .env, so the models go there and not to HF_HOME/hub
hf download Qwen/Qwen2-Audio-7B-Instruct --cache-dir "$HF_HOME"
hf download nvidia/audio-flamingo-3-hf --cache-dir "$HF_HOME"
echo "Setup finished"
