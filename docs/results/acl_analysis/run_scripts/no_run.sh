#!/bin/bash
# usage (on node1): no_run.sh GPU then triples: NAME MODEL CKPT|base ... (run one after another)
# Names-only inference: real names, definitions removed from the prompt, 4 unseen tasks, test split.
GPU=$1; shift; B=/home/aneeraj/training/symbol_training; L=$B/logs_inference/2026-12-29; mkdir -p $L $B/no_done
cd /home/aneeraj/ICL-speech-text-LLM
while [ $# -ge 3 ]; do
  NAME=$1; MT=$2; CK=$3; shift 3; unset UNTRAINED CHECKPOINT_PATH
  if [ "$CK" = base ]; then export UNTRAINED=true; else export CHECKPOINT_PATH=$B/checkpoints/$CK; fi
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUM_WORKERS=1 CUDA_VISIBLE_DEVICES=$GPU MODEL_TYPE=$MT \
  DATASET_TYPE=ravdess_song-skit_s2i-minds14_fr-minds14_ko SPLIT=test VALIDATION_MODES=original NUM_EXAMPLES=0 NO_LEGEND=true \
  RUN_NAME=$NAME _NOHUP_LAUNCHED=1 bash hpc/submit_symbol_inference_test.sh >> $L/$NAME.log 2>&1
  echo "exit=$? $(date)" > $B/no_done/$NAME
done
