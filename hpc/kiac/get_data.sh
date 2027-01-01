#!/usr/bin/env bash
# Download the processed datasets from the private Hugging Face data repo. Can be repeated: existing files are kept.
#   bash get_data.sh test     the four unseen test sets (about 250 MB)
#   bash get_data.sh train    all splits of the seven tasks of the paper (about 13 GB, mostly HVB)
#   bash get_data.sh minds    all splits of MInDS English, French and Korean
#   bash get_data.sh check    list what is present and what is missing
set -euo pipefail
DATA_DIR="${DATA_DIR:-$HOME/data}"
TASKS="cremad ravdess_song skit_s2i minds14_en minds14_fr minds14_ko"

get() {
  : "${DATA_REPO:?set DATA_REPO to the private Hugging Face data repo}"
  local args=(); for p in "$@"; do args+=(--include "$p"); done
  hf download "$DATA_REPO" --repo-type dataset --local-dir "$DATA_DIR" "${args[@]}"
}
has() { [[ -n "$(find "$DATA_DIR/$1" -name '*.arrow' -size +0 2>/dev/null | head -1)" ]]; }

case "${1:-}" in
  test)  get "ravdess_song_test_*" "skit_s2i_test_*" "minds14_fr_test_*" "minds14_ko_test_*" ;;
  train) get "asapp/slue-phase-2_hvb_*" "cremad_*" "ravdess_song_*" "skit_s2i_*" "minds14_*" ;;
  minds) get "minds14_en_*" "minds14_fr_*" "minds14_ko_*" ;;
  check)
    for t in asapp/slue-phase-2_hvb $TASKS; do for s in train validation test; do
      d="${t}_${s}_5fewshots"; if has "$d"; then echo "ok       $d"; else echo "MISSING  $d"; fi
      case $t in *hvb|cremad|ravdess_song)
        d="${t}_${s}_audio_lookup"; if has "$d"; then echo "ok       $d"; else echo "MISSING  $d"; fi ;; esac
    done; done
    echo "Not in the backup (see README): VoxCeleb, VoxPopuli, MELD, Speech Commands, SPRSound, HeySQuAD" ;;
  *) echo "usage: get_data.sh test|train|minds|check" >&2; exit 1 ;;
esac
