#!/usr/bin/env bash
# Run on KIAC, once. Can be repeated: finished steps are skipped.
set -euo pipefail
cd "$(dirname "$0")"
: "${BACKUP_REPO:?set BACKUP_REPO to the private Hugging Face backup repo}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"   # set to a scratch path first if home is small

cat > "$HOME/ICL-speech-text-LLM/.env" <<EOF
PROJECT_ROOT=$HOME/ICL-speech-text-LLM
BASE_DATA_DIR=$HOME/data
BASE_OUTPUT_DIR=$HOME/training/symbol_training
QWEN_MODEL_NAME=Qwen/Qwen2-Audio-7B-Instruct
FLAMINGO_MODEL_NAME=nvidia/audio-flamingo-3-hf
HF_HOME=$HF_HOME
TRANSFORMERS_CACHE=$HF_HOME
RAVDESS_SONG_TEST_PATH=$HOME/data/ravdess_song_test_5fewshots
RAVDESS_SONG_TEST_LOOKUP=$HOME/data/ravdess_song_test_audio_lookup
SKIT_S2I_TEST_PATH=$HOME/data/skit_s2i_test_5fewshots
MINDS14_FR_TEST_PATH=$HOME/data/minds14_fr_test_5fewshots
MINDS14_KO_TEST_PATH=$HOME/data/minds14_ko_test_5fewshots
EOF

for e in qwen flamingo; do
  conda env list | grep -qE "^$e " || conda env create -f "$e.yml"
done

hf download "$BACKUP_REPO" --local-dir "$HOME/training/symbol_training" \
  --include "checkpoints/2026-08-28/235131_qa_h-cr-m14en_nosym/lora_epoch5_final.pt" \
  --include "checkpoints/2026-08-29/003509_af_h-cr-m14en_nosym_swap_per_instance/lora_epoch5_final.pt" \
  --include "checkpoints/2026-08-29/003530_af_h-cr-m14en_nosym_swap_per_instance/lora_epoch5_final.pt"
# TRANSFORMERS_CACHE equals HF_HOME in .env, so the models go there and not to HF_HOME/hub
hf download Qwen/Qwen2-Audio-7B-Instruct --cache-dir "$HF_HOME"
hf download nvidia/audio-flamingo-3-hf --cache-dir "$HF_HOME"
echo "Setup finished"
