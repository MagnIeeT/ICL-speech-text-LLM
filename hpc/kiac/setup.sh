#!/usr/bin/env bash
# Set up the project on a new cluster (written for KIAC). Run it as a job: see setup.sbatch.
# Safe to repeat: finished steps are skipped, interrupted downloads continue, a half-made environment is rebuilt.
set -Eeuo pipefail
NEW=""
trap 'echo "error at line $LINENO: $BASH_COMMAND" >&2' ERR
trap 'rc=$?; if [[ -n "$NEW" ]]; then rm -f "$NEW"; fi; if [[ $rc != 0 ]]; then echo "SETUP FAILED, see the message above" >&2; fi' EXIT
step() { echo; echo "== $(date '+%H:%M:%S') $*"; }

# --- settings -----------------------------------------------------------------
for v in BACKUP_REPO DATA_REPO SCRATCH_DIR; do   # two private Hugging Face repos and your own scratch folder
  [[ -n "${!v:-}" ]] || { echo "set $v first, see README.md" >&2; exit 1; }
done
cd "$(dirname "${BASH_SOURCE[0]}")"
ROOT="$(cd ../.. && pwd)"
RUNS="$HOME/training/symbol_training"
CONDA_DIR="${CONDA_DIR:-$HOME/miniconda3}"
STATE="$HOME/.icl_setup"                              # which environments this script made and finished
export DATA_DIR="$SCRATCH_DIR/data"
export HF_HOME="$SCRATCH_DIR/hf"                      # models go to $HF_HOME/hub, the standard place
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"   # the token stays in home, not in scratch
export HF_HUB_DISABLE_PROGRESS_BARS=1
export CONDA_PKGS_DIRS="$SCRATCH_DIR/cache/conda" PIP_CACHE_DIR="$SCRATCH_DIR/cache/pip"
export PYTHONNOUSERSITE=1                             # ignore packages in ~/.local
# Some pinned helper packages ask for a CUDA 13 driver. PyTorch itself uses CUDA 11.8 (qwen) and 12.4 (flamingo).
export CONDA_OVERRIDE_CUDA=13.3

# --- checks before anything is written ------------------------------------------
step "Checks"
[[ -f "$CONDA_DIR/etc/profile.d/conda.sh" ]] || { echo "no conda in $CONDA_DIR" >&2; exit 1; }
set +u; . "$CONDA_DIR/etc/profile.d/conda.sh"; conda activate base; set -u
command -v hf >/dev/null || { echo "no hf command: pip install huggingface_hub in the base environment" >&2; exit 1; }
[[ -s "$HF_TOKEN_PATH" ]] || { echo "no Hugging Face token: run hf auth login" >&2; exit 1; }
mkdir -p "$SCRATCH_DIR" "$RUNS" "$STATE"
for d in data hf cache; do mkdir -p "$SCRATCH_DIR/$d"; chmod 700 "$SCRATCH_DIR/$d"; done   # private: scratch is shared
free_gb() { df -Pk "$1" | awk 'NR==2 {print int($4/1048576)}'; }
echo "free: home $(free_gb "$HOME") GB, scratch $(free_gb "$SCRATCH_DIR") GB (whole disk, not your quota)"
if [[ $(free_gb "$HOME") -lt 30 || $(free_gb "$SCRATCH_DIR") -lt 80 ]]; then
  echo "need 30 GB in home and 80 GB in scratch" >&2; exit 1; fi
grep -m1 "Kernel Module" /proc/driver/nvidia/version 2>/dev/null || echo "NVIDIA driver version not visible"

# --- .env -----------------------------------------------------------------------
step ".env"
NEW="$(mktemp "$ROOT/.env.XXXXXX")"
cat > "$NEW" <<EOF
PROJECT_ROOT=$ROOT
BASE_DATA_DIR=$DATA_DIR
BASE_OUTPUT_DIR=$RUNS
CHECKPOINT_DIR=$RUNS/checkpoints
METRICS_DIR=$RUNS/metrics
LOGS_DIR=$RUNS/logs
QWEN_MODEL_NAME=Qwen/Qwen2-Audio-7B-Instruct
FLAMINGO_MODEL_NAME=nvidia/audio-flamingo-3-hf
HF_HOME=$HF_HOME
HF_TOKEN_PATH=$HF_TOKEN_PATH
HF_BACKUP_REPO=$BACKUP_REPO
PYTHONNOUSERSITE=1
EOF
# paths of the seven tasks: NAME_{TRAIN,VAL,TEST}_{PATH,LOOKUP}
for t in HVB=asapp/slue-phase-2_hvb CREMAD=cremad RAVDESS_SONG=ravdess_song SKIT_S2I=skit_s2i \
         MINDS14_EN=minds14_en MINDS14_FR=minds14_fr MINDS14_KO=minds14_ko; do
  for s in TRAIN=train VAL=validation TEST=test; do
    echo "${t%%=*}_${s%%=*}_PATH=$DATA_DIR/${t#*=}_${s#*=}_5fewshots"
    case $t in HVB=*|CREMAD=*|RAVDESS_SONG=*) echo "${t%%=*}_${s%%=*}_LOOKUP=$DATA_DIR/${t#*=}_${s#*=}_audio_lookup" ;; esac
  done
done >> "$NEW"
if cmp -s "$NEW" "$ROOT/.env"; then echo "unchanged"; else
  if [[ -f "$ROOT/.env" ]]; then cp -p "$ROOT/.env" "$ROOT/.env.old.$(date +%Y%m%d_%H%M%S)"; fi
  mv "$NEW" "$ROOT/.env"; echo "written"; fi

# --- downloads: small private files first, so that a token problem shows at once -----
step "Test data, symbol maps and three checkpoints"
bash get_data.sh "${DATA_SET:-test}"      # DATA_SET=train gets all splits of the seven tasks (13 GB)
CKPTS=(2026-08-28/235131_qa_h-cr-m14en_nosym
       2026-08-29/003509_af_h-cr-m14en_nosym_swap_per_instance
       2026-08-29/003530_af_h-cr-m14en_nosym_swap_per_instance)
inc=(--include "symbol_maps/*"); for c in "${CKPTS[@]}"; do inc+=(--include "checkpoints/$c/lora_epoch5_final.pt"); done
hf download "$BACKUP_REPO" --local-dir "$RUNS" "${inc[@]}"

step "Base models (51 GB)"
hf download Qwen/Qwen2-Audio-7B-Instruct
hf download nvidia/audio-flamingo-3-hf

# --- conda environments -----------------------------------------------------------
make_env() {  # name
  local e=$1 prefix="$CONDA_DIR/envs/$1" want
  want="$(sha256sum "$e.yml" | cut -c1-16)"
  if [[ -d "$prefix" && "$(cat "$STATE/$e" 2>/dev/null || true)" == "$want" ]]; then echo "$e: already done"; return; fi
  if [[ -d "$prefix" ]]; then
    [[ -f "$STATE/$e" ]] || { echo "$prefix exists but was not made by this script; rename it first" >&2; exit 1; }
    echo "$e: unfinished or changed, building it again"; rm -rf -- "$prefix"
  fi
  echo started > "$STATE/$e"
  conda env create -q -n "$e" -f "$e.yml"
  echo "$want" > "$STATE/$e"
}
for e in qwen flamingo; do step "Environment $e"; make_env "$e"; done

# --- final check, on the CPU ---------------------------------------------------------
step "Final check"
set -a; . "$ROOT/.env"; set +a
check_env() {  # environment backend-module model
  ( cd "$ROOT"; set +u; conda activate "$1"; set -u
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}" HF_HUB_OFFLINE=1   # offline: must work from the files we have
    python inference.py --help > /dev/null
    python - "$2" "$3" <<'EOF'
import importlib, sys
import bitsandbytes, torch, transformers
from huggingface_hub import snapshot_download
importlib.import_module(sys.argv[1])
snapshot_download(sys.argv[2])
transformers.AutoProcessor.from_pretrained(sys.argv[2])
print("ok  torch", torch.__version__, " CUDA", torch.version.cuda, " transformers", transformers.__version__, " model", sys.argv[2])
EOF
  )
}
check_env qwen models.backends.custom_qwen "$QWEN_MODEL_NAME"
check_env flamingo models.backends.custom_flamingo "$FLAMINGO_MODEL_NAME"
for c in "${CKPTS[@]}"; do [[ -s "$RUNS/checkpoints/$c/lora_epoch5_final.pt" ]] || { echo "missing checkpoint $c" >&2; exit 1; }; done
for m in fixed_draw1 generic_shuf1; do [[ -s "$RUNS/symbol_maps/$m.json" ]] || { echo "missing symbol map $m" >&2; exit 1; }; done
missing="$(bash get_data.sh check | grep MISSING || true)"
if [[ "${DATA_SET:-test}" == test ]]; then missing="$(grep -E '(ravdess_song|skit_s2i|minds14_fr|minds14_ko)_test' <<< "$missing" || true)"; fi
[[ -z "$missing" ]] || { echo "$missing" >&2; exit 1; }
du -sh "$SCRATCH_DIR"/{hf,data,cache} "$CONDA_DIR"/envs/{qwen,flamingo} "$RUNS"
step "SETUP FINISHED"
