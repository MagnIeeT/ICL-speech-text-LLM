"""Paired bootstrap between recipes (unseen-task macro F1), over test items and training seeds.

Three views of uncertainty:
  item  : resample test items (stratified by task), seed-1 checkpoints only
  mean  : resample items, each recipe scored as the mean over its seeds
  both  : resample items and, independently per recipe, its seeds (with replacement)
Also lists the delta for every seed pair.
Usage: python analysis/old/e3_to_e8/bootstrap.py [--n 1000] [--set qwen_real|af_real|af_label1|qwen_sym]
"""
import argparse, glob, json, os
import numpy as np

M = "/home/aneeraj/training/symbol_training/metrics"
TASKS = ["ravdess_song", "skit_s2i", "minds14_fr", "minds14_ko"]
GEN = "fixed_generic_shuf1"
AF = "2026-12-20/af_nt_{}_s{}"
SETS = {
    "qwen_real": ({"IT": [("2026-09-01/235158_*", "original"), ("2026-09-01/235236_*", "original"), ("2026-09-02/092914_*", "original")],
                   "Sym": [("2026-09-02/092928_*", "original"), ("2026-09-02/093100_*", "original"), ("2026-09-02/093251_*", "original")],
                   "Mixed": [("2026-11-28/nt_A0sym", "original")]},
                  [("IT", "Sym"), ("IT", "Mixed"), ("Mixed", "Sym")]),
    "qwen_sym": ({"IT": [(f"2026-12-21/fx_IT_s{s}", "fixed") for s in (1, 2, 3)],
                  "Sym": [(f"2026-11-25/fx_Sym_s{s}_d1", "fixed") for s in (1, 2, 3)]},
                 [("Sym", "IT")]),
    "af_real": ({r: [(AF.format(r, s), "original") for s in (1, 2, 3)] for r in ("IT", "Sym")}, [("IT", "Sym")]),
    "af_label1": ({r: [(AF.format(r, s), GEN) for s in (1, 2, 3)] for r in ("IT", "Sym")}, [("Sym", "IT")]),
}


def load(src):
    pattern, mode = src
    d = glob.glob(os.path.join(M, pattern))
    assert len(d) == 1, (pattern, d)
    f = glob.glob(os.path.join(d[0], "*_p.json"))[0]
    out = {t: [] for t in TASKS}
    for x in json.load(open(f)):
        if x["dataset_type"] in out and x["validation_mode"] == mode:
            out[x["dataset_type"]].append((x["text"], str(x["true_label"]).strip().lower(),
                                           str(x["predicted_label"]).strip().lower()))
    return out


def per_class_counts(gold, pred, classes):
    """tp, fp, fn indicator arrays per item and class, so resampled F1 is a weighted sum."""
    g = np.array([[x == c for c in classes] for x in gold])
    p = np.array([[x == c for c in classes] for x in pred])
    return g & p, ~g & p, g & ~p


def macro_f1(cnt, w):
    tp, fp, fn = (w @ a for a in cnt)
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.maximum(den, 1e-9), 0.0).mean(axis=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--set", default="qwen_real", choices=list(SETS))
    ap.add_argument("--tasks", default=",".join(TASKS), help="comma-separated subset of tasks")
    args = ap.parse_args()
    RUNS, COMPARE = SETS[args.set]
    TASKS[:] = args.tasks.split(",")
    rng = np.random.default_rng(0)
    data = {r: [load(p) for p in ps] for r, ps in RUNS.items()}
    ref = data["IT"][0]
    for r, seeds in data.items():
        for s in seeds:
            for t in TASKS:
                assert [x[:2] for x in s[t]] == [x[:2] for x in ref[t]], (r, t)
    # counts[r][seed][task] = (tp, fp, fn) item x class arrays
    counts, classes = {}, {}
    for t in TASKS:
        classes[t] = sorted({x[1] for x in ref[t]})
    for r, seeds in data.items():
        counts[r] = [{t: per_class_counts([x[1] for x in s[t]], [x[2] for x in s[t]], classes[t]) for t in TASKS}
                     for s in seeds]
    # bootstrap weights per task: n x items (multinomial counts)
    W = {t: rng.multinomial(len(ref[t]), [1 / len(ref[t])] * len(ref[t]), size=args.n) for t in TASKS}
    ones = {t: np.ones((1, len(ref[t]))) for t in TASKS}

    def score(r, seed, w):  # unseen-task average macro F1, shape (rows,)
        return np.mean([macro_f1(counts[r][seed][t], w[t]) for t in TASKS], axis=0)

    point = {r: [score(r, s, ones)[0] for s in range(len(counts[r]))] for r in counts}
    print(f"Point estimates (unseen-task macro F1, {args.set}):")
    for r, v in point.items():
        print(f"  {r:6} seeds {[round(x, 3) for x in v]}  mean {np.mean(v):.3f}")
    boot = {r: np.stack([score(r, s, W) for s in range(len(counts[r]))]) for r in counts}  # seeds x n
    print(f"\nPaired bootstrap, {args.n} resamples, 95% CI of delta (first minus second):")
    for a, b in COMPARE:
        d_item = boot[a][0] - boot[b][0]
        d_mean = boot[a].mean(0) - boot[b].mean(0)
        ia = rng.integers(0, len(counts[a]), (args.n, len(counts[a])))
        ib = rng.integers(0, len(counts[b]), (args.n, len(counts[b])))
        cols = np.arange(args.n)[:, None]
        d_both = boot[a].T[cols, ia].mean(1) - boot[b].T[cols, ib].mean(1)
        pairs = [pa - pb for pa in point[a] for pb in point[b]]
        print(f"  {a} vs {b}")
        for name, d, pt in (("item (seed 1)", d_item, point[a][0] - point[b][0]),
                            ("item (seed mean)", d_mean, np.mean(point[a]) - np.mean(point[b])),
                            ("item + seed", d_both, np.mean(point[a]) - np.mean(point[b]))):
            lo, hi = np.percentile(d, [2.5, 97.5])
            print(f"    {name:17} delta {pt:+.3f}  CI [{lo:+.3f}, {hi:+.3f}]  P(delta<=0) {np.mean(d <= 0):.3f}")
        print(f"    seed pairs: {len(pairs)} deltas from {min(pairs):+.3f} to {max(pairs):+.3f}")


if __name__ == "__main__":
    main()
