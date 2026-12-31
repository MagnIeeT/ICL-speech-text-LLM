#!/usr/bin/env python3
"""Copy inference results (metrics and logs) between a machine and the private Hugging Face backup repo.

  python hpc/sync_results.py push <results root>   # cluster, after each job: upload what is new or changed
  python hpc/sync_results.py pull <results root>   # Mac, daily: download what is missing
  python hpc/sync_results.py code <git repo>...    # report work that is not committed or not pushed

<results root> is training/symbol_training; HF_BACKUP_REPO names the repo. Nothing is ever deleted, and `pull`
does not overwrite a local file that differs: it reports it, except for logs that have only grown.
"""
import argparse
import logging
import os
import subprocess
import sys
import time

from hf_backup import _api, _online_env

FOLDERS = ("metrics", "logs_inference")   # training logs and checkpoints are uploaded by hf_backup.py


def remote_files(api, repo, folders):
    from huggingface_hub.hf_api import RepoFile
    return {f.path: f.size for f in api.list_repo_tree(repo, recursive=True)
            if isinstance(f, RepoFile) and f.path.split("/")[0] in folders}


def local_files(root, folders):
    out = {}
    for top in folders:
        for d, _, names in os.walk(os.path.join(root, top)):
            for n in names:
                p = os.path.join(d, n)
                if not n.startswith(".") and os.path.getsize(p):
                    out[os.path.relpath(p, root).replace(os.sep, "/")] = os.path.getsize(p)
    return out


def push(repo, root, tries=5):
    """One commit for everything new, so a file that failed after an earlier job is included now."""
    from huggingface_hub import CommitOperationAdd
    for i in range(tries):
        try:
            api = _api(repo)
            have, mine = remote_files(api, repo, FOLDERS), local_files(root, FOLDERS)
            todo = sorted(p for p, size in mine.items() if have.get(p) != size)
            if todo:
                # bytes are read now: a job that is still writing its log must not change a file during the upload
                ops = [CommitOperationAdd(p, open(os.path.join(root, p), "rb").read()) for p in todo]
                api.create_commit(repo, ops, commit_message=f"Results: {len(todo)} files")
            logging.info("results backup: %d files uploaded, %d already there", len(todo), len(mine) - len(todo))
            return True
        except Exception as e:  # network trouble, or another job committed at the same moment
            logging.warning("results backup: try %d of %d failed: %s", i + 1, tries, e)
            if i + 1 < tries:
                time.sleep(15 * (i + 1))
    return False


def pull(repo, root, dry=False):
    from huggingface_hub import snapshot_download
    api = _api(repo)
    have, mine = remote_files(api, repo, FOLDERS), local_files(root, FOLDERS)
    new = [p for p in have if p not in mine]
    grown = [p for p in have if p in mine and p.endswith(".log") and have[p] > mine[p]]
    differ = [p for p in have if p in mine and have[p] != mine[p] and p not in grown]
    print(f"{len(new)} new, {len(grown)} longer logs, {len(differ)} differ (kept as they are), "
          f"{sum(have[p] for p in new + grown) / 1e6:.1f} MB")
    for p in differ:
        print("  differs:", p)
    if dry or not new + grown:
        return True
    snapshot_download(repo, local_dir=root, allow_patterns=[p.replace("[", "[[]") for p in new + grown])
    now = local_files(root, FOLDERS)
    left = [p for p in new + grown if now.get(p) != have[p]]
    print("missing after download:", left) if left else print("all downloaded")
    return not left


def code(repos):
    ok = True
    for r in repos:
        def git(*a):
            return subprocess.run(["git", "-C", r, *a], capture_output=True, text=True)
        fetched = git("fetch", "-q").returncode == 0
        dirty = git("status", "--porcelain").stdout.splitlines()
        counts = git("rev-list", "--left-right", "--count", "@{u}...HEAD").stdout.split() or ["?", "?"]
        clean = fetched and not dirty and counts == ["0", "0"]
        ok &= clean
        print(f"{'ok ' if clean else 'LOOK'} {os.path.basename(os.path.abspath(r))}: {len(dirty)} uncommitted files, "
              f"{counts[1]} commits not pushed, {counts[0]} to pull" + ("" if fetched else ", fetch failed"))
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["push", "pull", "code"])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--dry", action="store_true", help="with pull: only show what would be downloaded")
    a = ap.parse_args()
    if len(_online_env()) != len(os.environ):  # the hub library reads these when it is imported
        os.execve(sys.executable, [sys.executable] + sys.argv, _online_env())
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    for name in ("httpx", "httpx2"):
        logging.getLogger(name).setLevel(logging.WARNING)
    if a.action == "code":
        sys.exit(0 if code(a.paths) else 1)
    repo_id = os.environ["HF_BACKUP_REPO"]
    sys.exit(0 if (push(repo_id, a.paths[0]) if a.action == "push" else pull(repo_id, a.paths[0], a.dry)) else 1)
