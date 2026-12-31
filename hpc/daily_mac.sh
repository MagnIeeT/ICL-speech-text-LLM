#!/usr/bin/env bash
# Daily on the Mac: fetch new results from the private Hugging Face repo, and report code that is not pushed.
# Needs HF_BACKUP_REPO, RESULTS_ROOT, PYTHON (with huggingface_hub) and REPOS (space separated). Commits and pushes nothing.
set -uo pipefail
cd "$(dirname "$0")/.."
echo "=== $(date '+%Y-%m-%d %H:%M')"
bad=0
"$PYTHON" hpc/sync_results.py pull "$RESULTS_ROOT" || bad=1
# shellcheck disable=SC2086
"$PYTHON" hpc/sync_results.py code $REPOS || bad=1
[[ $bad == 0 ]] || osascript -e 'display notification "Look at the daily backup log" with title "Research backup"' 2>/dev/null
exit $bad
