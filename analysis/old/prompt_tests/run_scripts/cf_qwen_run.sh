#!/bin/bash
# usage (on node1): cf_qwen_run.sh GPU NAME FLIP_SEED CKPT|base
# Flip inference (real names shuffled onto other definitions) for one Qwen checkpoint, 4 unseen tasks, test split.
GPU=$1; NAME=$2; FS=$3; CK=$4
B=/home/aneeraj/training/symbol_training
if [ "$CK" = base ]; then export UNTRAINED=true; else export CHECKPOINT_PATH=$B/checkpoints/$CK; fi
mkdir -p $B/logs_inference/$(date +%Y-%m-%d) $B/cf_done
cd /home/aneeraj/ICL-speech-text-LLM
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUM_WORKERS=1 \
CUDA_VISIBLE_DEVICES=$GPU MODEL_TYPE=qwen DATASET_TYPE=ravdess_song-skit_s2i-minds14_fr-minds14_ko SPLIT=test \
VALIDATION_MODES=flipped VAL_FLIP_SEED=$FS RUN_NAME=$NAME _NOHUP_LAUNCHED=1 \
bash hpc/submit_symbol_inference_test.sh >> $B/logs_inference/$(date +%Y-%m-%d)/$NAME.log 2>&1
echo "exit=$? $(date)" > $B/cf_done/$NAME
