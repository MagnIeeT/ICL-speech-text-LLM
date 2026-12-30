"""Does the name effect grow with item difficulty, beyond baseline instability?

Difficulty of item i for checkpoint X: share of checkpoints of the OTHER strategies
(same backbone, pre-trained excluded) that are wrong on i under label1..N (name-free).
Name effect: disagreement(real, label1) minus disagreement(symbols, label1), the
second being the instability between two meaningless namings. Items where any of
the three answers is off-list are excluded.

Usage:  python analysis/paper/difficulty.py
"""
import glob, json, os
from collections import defaultdict

M = os.path.expanduser("~/training/symbol_training/metrics")
UNSEEN = ["ravdess_song", "skit_s2i", "minds14_fr", "minds14_ko"]
GEN = "fixed_generic_shuf1"

# strategy -> list of checkpoints; checkpoint = {naming: (run, mode)}
QWEN = {
    "IT": [{"real": ("2026-09-01/235158_*", "original"), "sym": ("2026-12-21/fx_IT_s1", "fixed"), "gen": ("2026-11-25/gl_IT_s1_g1", "fixed")}],
    "DefCheck": [{"real": ("2026-11-25/fx_A2_s1_d1", "original"), "sym": ("2026-11-25/fx_A2_s1_d1", "fixed"), "gen": ("2026-11-25/gl_A2_s1_g1", "fixed")}],
    "Sym": [{"real": ("2026-09-02/092928_*", "original"), "sym": ("2026-11-25/fx_Sym_s1_d1", "fixed"), "gen": ("2026-11-25/gl_Sym_s1_g1", "fixed")}],
    "Mixed": [{"real": ("2026-11-28/nt_A0sym", "original"), "sym": ("2026-11-28/nt_A0sym", "fixed"), "gen": ("2026-11-28/nt_A0sym", GEN)}],
}
AF3 = {s: [{"real": (f"2026-12-20/af_nt_{s}_s{k}", "original"), "sym": (f"2026-12-20/af_nt_{s}_s{k}", "fixed"),
            "gen": (f"2026-12-20/af_nt_{s}_s{k}", GEN)} for k in (1, 2, 3)] for s in ("IT", "Sym")}
MQ = {s: [{n: (f"2026-12-21/meld_qa_{s}", m) for n, m in (("real", "original"), ("sym", "fixed"), ("gen", GEN))}]
      for s in ("IT", "DefCheck", "Sym", "Mixed")}
MA = {s: [{n: (f"2026-12-21/meld_af_{s}", m) for n, m in (("real", "original"), ("sym", "fixed"), ("gen", GEN))}]
      for s in ("IT", "Sym")}

_c = {}


def load(run, mode, tasks):
    f = glob.glob(f"{M}/{run}/*_p.json")
    assert len(f) == 1, run
    if f[0] not in _c:
        _c[f[0]] = json.load(open(f[0]))
    out, seen = {}, defaultdict(int)
    for x in _c[f[0]]:
        if x["dataset_type"] in tasks and x["validation_mode"] == mode:
            k = (x["dataset_type"], x["text"], str(x["true_label"]).strip().lower())
            seen[k] += 1
            out[(k, seen[k])] = str(x["predicted_label"]).strip().lower()
    return out


def run(name, strategies, tasks):
    ck = []  # (strategy, {naming: preds})
    for s, lst in strategies.items():
        for c in lst:
            ck.append((s, {n: load(r, m, tasks) for n, (r, m) in c.items()}))
    keys = set.intersection(*[set(p[n]) for _, p in ck for n in p])
    labels = defaultdict(set)
    for (t, _, g), _ in keys:
        labels[t].add(g)
    bins = defaultdict(lambda: [0, 0, 0])  # n, real-vs-gen flips, sym-vs-gen flips
    for s, p in ck:
        others = [q for s2, q in ck if s2 != s]
        for k in keys:
            (t, _, g), _ = k
            a = [p[n][k] for n in ("real", "sym", "gen")]
            if any(v not in labels[t] for v in a):
                continue
            d = sum(q["gen"][k] != g for q in others) / len(others)
            b = "easy (0)" if d == 0 else "hard (all)" if d == 1 else "mid"
            bins[b][0] += 1
            bins[b][1] += a[0] != a[2]
            bins[b][2] += a[1] != a[2]
    print(f"\n{name}  (difficulty = share of other-strategy checkpoints wrong under label1)")
    for b in ("easy (0)", "mid", "hard (all)"):
        n, r, c = bins[b]
        if n:
            print(f"  {b:10} n={n:5d}  real-vs-label1 {r/n:5.1%}  symbols-vs-label1 {c/n:5.1%}  name effect {100*(r-c)/n:+5.1f} pts")


if __name__ == "__main__":
    run("Qwen2-Audio, unseen tasks", QWEN, UNSEEN)
    run("AF3, unseen tasks", AF3, UNSEEN)
    run("Qwen2-Audio, MELD", MQ, ["meld_emotion"])
    run("AF3, MELD", MA, ["meld_emotion"])
