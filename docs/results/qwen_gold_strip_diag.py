"""Qwen held-out diagnostic: does the model still pick the gold label once its definition is removed?

Per method (IT, Sym, Flip, Mix), held-out test, accuracy:
  full     : full definitions (baseline eval of the same checkpoint)
  sg       : only the gold definition stripped
  flip     : counterfactual swap of label words (fixed sha256 derangement)
for both original labels and fresh symbols (sg only for symbols).

Some eval batches were skipped (CUDA OOM when two evals shared a GPU), so records are
paired with an order-preserving alignment on (text, true_label) instead of by index.
Usage: qwen_diag.py [--csv out.csv]
"""
import json, glob, collections, difflib, sys, os

E = "/home/aneeraj/training/eval_speech/metrics"
S = "/home/aneeraj/training/symbol_training/metrics"
D = f"{E}/2026-11-19"
HELD = ["skit_s2i", "ravdess_song", "minds14_fr", "minds14_ko"]
METHODS = ["IT", "Sym", "Flip", "Mix"]
# full-definition baseline evals of the same checkpoints (first match wins per dataset)
BASE = {
    "IT":   [f"{S}/2026-09-01/235158_*/*_p.json"],
    "Sym":  [f"{D}/diag_Sym_full_heldout/*_p.json"],
    "Flip": [f"{S}/2026-09-03/183002_*/*_p.json"],
    "Mix":  [f"{E}/2026-11-17/sp_mixfull_full3/*_p.json", f"{E}/2026-11-16/sp_mixfull/*_p.json"],
}
FULL_N = {"skit_s2i": 1400, "ravdess_song": 264, "minds14_fr": 106, "minds14_ko": 119}
_cache = {}


def load(pattern):
    if pattern not in _cache:
        f = glob.glob(pattern)
        _cache[pattern] = json.load(open(f[0])) if len(f) == 1 else None
    return _cache[pattern]


def recs(data, mode, ds):
    return [r for r in (data or []) if r["validation_mode"] == mode and r["dataset_type"] == ds]


def base_recs(meth, mode, ds):
    for p in BASE[meth]:
        r = recs(load(p), mode, ds)
        if len(r) >= FULL_N[ds]:
            return r
    return []


def align(A, B):
    ka = [(r["text"], r["true_label"]) for r in A]
    kb = [(r["text"], r["true_label"]) for r in B]
    sm = difflib.SequenceMatcher(None, ka, kb, autojunk=False)
    return [(A[m.a + i], B[m.b + i]) for m in sm.get_matching_blocks() for i in range(m.size)]


ok = lambda r: r["predicted_label"] == r["true_label"]
COLS = ["method", "dataset",
        "orig_full", "orig_sg", "orig_sg_kept", "flip", "flip_kept", "flip_prior_word",
        "sym_full", "sym_sg", "sym_sg_kept", "sym_sg_invalid"]
rows = []
for meth in METHODS:
    sg = load(f"{D}/diag_{meth}_sg_heldout/*_p.json")
    fl = load(f"{D}/diag_{meth}_flip_heldout/*_p.json")
    sf = load(f"{D}/diag_{meth}_sgfresh_heldout/*_p.json")
    tot = collections.Counter()
    for ds in HELD + ["ALL"]:
        if ds == "ALL":
            c = tot
        else:
            c = collections.Counter()
            labels = {r["true_label"] for r in base_recs(meth, "original", ds) or recs(sg, "original", ds)}
            for mode, run, key in [("original", sg, "o"), ("fresh", sf, "s")]:
                B, X = base_recs(meth, mode, ds), recs(run, mode, ds)
                c[f"{key}_bn"] += len(B); c[f"{key}_bok"] += sum(map(ok, B))
                c[f"{key}_xn"] += len(X); c[f"{key}_xok"] += sum(map(ok, X))
                if key == "s":
                    c["s_inv"] += sum(r["predicted_label"] not in labels for r in X)
                for b, x in align(B, X):
                    c[f"{key}_pok"] += ok(b); c[f"{key}_pboth"] += ok(b) and ok(x)
            F = [r for r in recs(fl, "flipped", ds) if r["true_label"] in labels]  # drop unconverted first batch
            c["f_n"] += len(F); c["f_ok"] += sum(map(ok, F))
            c["f_prior"] += sum((r["raw_prediction"] or "").strip().lower() == r["true_label"].lower() for r in F)
            for b, x in align(base_recs(meth, "original", ds), F):
                c["f_pok"] += ok(b); c["f_pboth"] += ok(b) and ok(x)
            tot.update(c)
        r = lambda a, b: round(c[a] / c[b], 3) if c[b] else None
        rows.append([meth, ds,
                     r("o_bok", "o_bn"), r("o_xok", "o_xn"), r("o_pboth", "o_pok"),
                     r("f_ok", "f_n"), r("f_pboth", "f_pok"), r("f_prior", "f_n"),
                     r("s_bok", "s_bn"), r("s_xok", "s_xn"), r("s_pboth", "s_pok"), r("s_inv", "s_xn")])

fmt = lambda v: "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
print(",".join(COLS))
for row in rows:
    print(",".join(fmt(v) for v in row))
if "--csv" in sys.argv:
    out = sys.argv[sys.argv.index("--csv") + 1]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        f.write(",".join(COLS) + "\n")
        for row in rows:
            f.write(",".join(fmt(v) for v in row) + "\n")
    print(f"saved {out}")
