#!/bin/bash
# Waits for the 20 names-only inference runs, uploads their metrics and logs to the private HF backup, then checks them.
B=/home/aneeraj/training/symbol_training; H=/home/aneeraj/miniconda3/envs/qwen/bin; R=NeerajAgrawal/icl-speech-ch2-backup; D=2026-12-29
cd $B
for i in $(seq 1 720); do n=$(ls no_done 2>/dev/null | wc -l); [ "$n" -ge 20 ] && break; sleep 20; done
echo "[$(date)] finished markers: $n of 20"
for f in logs_inference/$D/no_*.log; do echo "$(basename $f) ok=$(grep -c 'COMPLETED SUCCESSFULLY' $f) tb=$(grep -c Traceback $f)"; done
for t in 1 2 3; do
  $H/hf upload $R metrics/$D metrics/$D --repo-type model --include "no_*/*" 2>&1 | grep -vi token | tail -1
  $H/hf upload $R logs_inference/$D logs_inference/$D --repo-type model --include "no_*.log" 2>&1 | grep -vi token | tail -1
  $H/python - <<'P' && break
import glob,sys
from huggingface_hub import HfApi
have=set(HfApi().list_repo_files("NeerajAgrawal/icl-speech-ch2-backup"))
need=glob.glob("metrics/2026-12-29/no_*/*.json")+glob.glob("logs_inference/2026-12-29/no_*.log")
miss=[f for f in need if f not in have]
print(f"on HF: {len(need)-len(miss)} of {len(need)} files", miss[:5]); sys.exit(bool(miss) or not need)
P
  sleep 60
done
echo "[$(date)] UPLOAD DONE"
