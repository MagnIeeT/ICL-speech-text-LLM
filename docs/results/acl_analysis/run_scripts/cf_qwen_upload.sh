#!/bin/bash
# Waits for the 10 Qwen flip inference runs, uploads their metrics and logs to the private HF backup, then checks them.
B=/home/aneeraj/training/symbol_training; H=/home/aneeraj/miniconda3/envs/qwen/bin; R=NeerajAgrawal/icl-speech-ch2-backup; D=2026-12-29
cd $B
for i in $(seq 1 720); do n=$(ls cf_done 2>/dev/null | wc -l); [ "$n" -ge 10 ] && break; sleep 20; done
echo "[$(date)] finished markers: $n of 10"
for f in logs_inference/$D/cf_qa_*.log; do echo "$(basename $f) ok=$(grep -c 'COMPLETED SUCCESSFULLY' $f) tb=$(grep -c Traceback $f)"; done
for t in 1 2 3; do
  $H/hf upload $R metrics/$D metrics/$D --repo-type model --include "cf_qa_*/*" 2>&1 | grep -vi token | tail -1
  $H/hf upload $R logs_inference/$D logs_inference/$D --repo-type model --include "cf_qa_*.log" 2>&1 | grep -vi token | tail -1
  $H/python - <<'P' && break
import glob,sys
from huggingface_hub import HfApi
have=set(HfApi().list_repo_files("NeerajAgrawal/icl-speech-ch2-backup"))
need=glob.glob("metrics/2026-12-29/cf_qa_*/*.json")+glob.glob("logs_inference/2026-12-29/cf_qa_*.log")
miss=[f for f in need if f not in have]
print(f"on HF: {len(need)-len(miss)} of {len(need)} files", miss[:5]); sys.exit(bool(miss) or not need)
P
  sleep 60
done
echo "[$(date)] UPLOAD DONE"
