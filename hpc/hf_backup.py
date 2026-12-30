#!/usr/bin/env python3
"""Back up training runs to a private Hugging Face repo. Used by the training launcher when HF_BACKUP_REPO is set.

The training code does not know about this file, so it can be left out of a code release.

  python hpc/hf_backup.py <checkpoint run dir> --watch              # during training: upload each new epoch
  python hpc/hf_backup.py <checkpoint run dir> --log <training log> # after training: upload the rest, check all

The second command also stores the log and best_epoch.json. It exits with 1 if anything is missing, so that
the launcher does not delete local checkpoints that have no copy.
"""
import argparse
import json
import logging
import os
import subprocess
import sys
import time
from glob import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def _online_env():
    """The launchers set TRANSFORMERS_OFFLINE=1, which also blocks uploads, so uploads run in a process without it."""
    return {k: v for k, v in os.environ.items() if k not in ("TRANSFORMERS_OFFLINE", "HF_HUB_OFFLINE")}


def _api(repo):
    from huggingface_hub import HfApi
    api = HfApi()
    if not api.repo_info(repo).private:
        raise RuntimeError(f"{repo} is public; refusing to upload")
    return api


def _run_prefix(run_dir):
    """.../checkpoints/<date>/<run> -> checkpoints/<date>/<run>, the layout of the backup repo."""
    run_dir = os.path.abspath(run_dir)
    return "/".join(["checkpoints", os.path.basename(os.path.dirname(run_dir)), os.path.basename(run_dir)])


def _upload(repo, path, dest, tries=3):
    for i in range(tries):
        try:
            _api(repo).upload_file(path_or_fileobj=path, path_in_repo=dest, repo_id=repo,
                                   commit_message=f"Backup {dest}")
            logging.info("HF backup: uploaded %s", dest)
            return True
        except Exception as e:  # network, login or quota problems must not stop training
            logging.warning("HF backup: try %d of %d failed for %s: %s", i + 1, tries, dest, e)
            if i + 1 < tries:
                time.sleep(20 * (i + 1))
    return False


def watch(repo, run_dir, every):
    """Upload each checkpoint once its size has stopped changing. Runs until the launcher stops it."""
    seen, done = {}, set()
    while True:
        for path in sorted(glob(os.path.join(run_dir, "*.pt"))):
            size = os.path.getsize(path)
            if path not in done and size and seen.get(path) == size:
                if _upload(repo, path, f"{_run_prefix(run_dir)}/{os.path.basename(path)}"):
                    done.add(path)
            seen[path] = size
        time.sleep(every)


def best_epoch(log_path):
    """The rule of the paper: best mean score on the training tasks with the original label names."""
    from prune_checkpoints import parse_log
    completed, tasks, epochs = parse_log(log_path)
    means = {}
    for ep, modes in sorted(epochs.items()):
        sc = modes.get("original") or {}
        if ep > 0 and tasks and all(t in sc for t in tasks):
            means[ep] = sum(sc[t] for t in tasks) / len(tasks)
    return {"rule": "highest mean validation score over the training tasks, original label names",
            "best_epoch": max(means, key=means.get) if means else None,
            "mean_score_per_epoch": means, "training_tasks": tasks, "training_completed": completed}


def finish(repo, run_dir, log_path):
    commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "-uno"], capture_output=True, text=True).stdout
    info = {**best_epoch(log_path), "git_commit": commit, "uncommitted_changes": bool(dirty.strip())}
    with open(os.path.join(run_dir, "best_epoch.json"), "w") as f:
        json.dump(info, f, indent=2)
    print("best epoch:", info["best_epoch"], info["mean_score_per_epoch"])

    prefix = _run_prefix(run_dir)
    want = {f"{prefix}/{os.path.basename(p)}": p for p in glob(os.path.join(run_dir, "*"))}
    log_dest = "/".join(["logs"] + os.path.abspath(log_path).split(os.sep)[-2:])
    want[log_dest] = log_path

    api = _api(repo)
    def missing():
        have = {i.path: i.size for i in api.get_paths_info(repo, list(want))}
        return {d: p for d, p in want.items() if have.get(d) != os.path.getsize(p)}
    for dest, path in missing().items():
        _upload(repo, path, dest)
    left = missing()
    # the launcher keeps writing to the log, so its size may differ; it only has to be there
    if log_dest in left and api.get_paths_info(repo, [log_dest]):
        del left[log_dest]
    print(f"HF backup: {len(want) - len(left)} of {len(want)} files stored", sorted(left))
    return not left


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--log")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--every", type=int, default=30, help="seconds between checks with --watch")
    a = ap.parse_args()
    if a.watch == bool(a.log):
        ap.error("give either --watch or --log")
    if len(_online_env()) != len(os.environ):  # the hub library reads these when it is imported
        os.execve(sys.executable, [sys.executable] + sys.argv, _online_env())
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    repo_id = os.environ["HF_BACKUP_REPO"]
    if a.watch:
        watch(repo_id, a.run_dir, a.every)
    sys.exit(0 if finish(repo_id, a.run_dir, a.log) else 1)
