#!/usr/bin/env bash
# Run on the Mac. Copies files only; starts nothing on the cluster.
set -euo pipefail
: "${KIAC:?set KIAC=user@host}"
CODE="$(cd "$(dirname "$0")/../.." && pwd)"
B="${BACKUP_DIR:-$(dirname "$CODE")}"      # holds data/, training/ and backup_env/
# Clone the code on the cluster first (README, step 1).
ssh "$KIAC" 'test -d ICL-speech-text-LLM/hpc/kiac && mkdir -p data training/symbol_training/symbol_maps'
rsync -av "$B"/data/{ravdess_song_test_5fewshots,ravdess_song_test_audio_lookup,skit_s2i_test_5fewshots,minds14_fr_test_5fewshots,minds14_ko_test_5fewshots} "$KIAC:data/"
rsync -av "$B/training/symbol_training/symbol_maps/" "$KIAC:training/symbol_training/symbol_maps/"
rsync -av "$B"/backup_env/{qwen,flamingo}.yml "$KIAC:ICL-speech-text-LLM/hpc/kiac/"
