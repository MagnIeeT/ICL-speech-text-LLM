#!/bin/bash
# usage (on node1): md_run.sh GPU then triples: NAME MODEL CKPT ... (run one after another)
# Missing-definition test: the correct class and others lose their definitions (half of all classes, same per clip for every model). Names stay.
# NAME containing _Sym_ is asked 3 ways: real names, fixed symbols, label1..N. The others: real names only.
GPU=$1; shift; B=/home/aneeraj/training/symbol_training; D=$(date +%Y-%m-%d); L=${LOGS_INFERENCE_DIR:-$B/logs_inference}/$D; DONE=${DONE_DIR:-$B/md_done}; mkdir -p $L $DONE
cd /home/aneeraj/ICL-speech-text-LLM
while [ $# -ge 3 ]; do
  NAME=$1; MT=$2; CK=$3; shift 3; MODES=original; MAPS=
  case $NAME in *_Sym_*) MODES=original,fixed; MAPS=$B/symbol_maps/fixed_draw1.json,$B/symbol_maps/generic_shuf1.json;; esac
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUM_WORKERS=1 CUDA_VISIBLE_DEVICES=$GPU MODEL_TYPE=$MT CHECKPOINT_PATH=$B/checkpoints/$CK \
  DATASET_TYPE=ravdess_song-skit_s2i-minds14_fr-minds14_ko SPLIT=test VALIDATION_MODES=$MODES SYMBOL_MAP_FILE=$MAPS NUM_EXAMPLES=0 \
  STRIP_GOLD_DEFINITION=true STRIP_EXTRA_DEFINITIONS=-1 RUN_NAME=$NAME _NOHUP_LAUNCHED=1 bash hpc/submit_symbol_inference_test.sh >> $L/$NAME.log 2>&1
  echo "exit=$? $(date)" > $DONE/$NAME
done
