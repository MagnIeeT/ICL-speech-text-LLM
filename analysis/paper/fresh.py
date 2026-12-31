"""Fresh look with IT, Sym, Flip x 3 seeds x 3 namings on both models (4 unseen tasks).
Per checkpoint: strict macro F1 per naming; agreement between namings (same seed) and
between seeds (same naming), the noise floor.  Usage: python analysis/paper/fresh.py"""
import itertools, sys
from statistics import mean
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from difficulty import load, UNSEEN, GEN

QR = {"IT": ["2026-09-01/235158_*", "2026-09-01/235236_*", "2026-09-02/092914_*"],
      "Sym": ["2026-09-02/092928_*", "2026-09-02/093100_*", "2026-09-02/093251_*"]}
# These three checkpoints were first tested at another epoch. The runs of 31 Dec use epoch 5, which is best on validation with real names, as for all others.
E5, E5_DAY = {("qa", "IT", 3), ("af", "Flip", 1), ("af", "Flip", 3)}, "2026-12-31"


def prompt_run(kind, a, st, s=None):
    """Run of a test prompt: no = names only, md = half the definitions, cf = wrong names. a: qa or af; s: seed, not used for base."""
    if st == "base":
        return f"{E5_DAY if kind == 'md' else '2026-12-29'}/{kind}_{a}_base"
    return f"{E5_DAY}/{kind}_{a}_{st}_s{s}_e5" if (a, st, s) in E5 else f"2026-12-29/{kind}_{a}_{st}_s{s}"


# AF3 only: names permuted per instance so they contradict the definitions (mode "flipped",
# predicted_label already mapped back to the class whose definition carried the answered name).
AF3_FLIPPED = {("base", 1): "2026-09-02/153300_*",
               ("IT", 1): "2026-09-02/151142_*", ("IT", 2): "2026-09-02/151202_*", ("IT", 3): "2026-09-02/152553_*",
               ("Sym", 1): "2026-09-02/152609_*", ("Sym", 2): "2026-09-02/152628_*", ("Sym", 3): "2026-09-02/152838_*",
               ("Flip", 1): prompt_run("cf", "af", "Flip", 1), ("Flip", 2): "2026-09-03/020043_*", ("Flip", 3): prompt_run("cf", "af", "Flip", 3)}


def ck(bb, st, s=1, flipped=False):
    """Prediction files for one checkpoint. st: IT, Sym, Flip (s = seed 1-3) or base (pre-trained, one run).
    Namings: real, sym (symbols), gen (label1..N); with flipped=True also 'flip' (AF3 only)."""
    out = _ck(bb, st, s)
    if flipped and bb == "af3":
        out["flip"] = (AF3_FLIPPED[(st, s)], "flipped")
    return out


def _ck(bb, st, s):
    if ({"qwen": "qa", "af3": "af"}[bb], st, s) in E5:
        r = f"{E5_DAY}/nt_qa_IT_s3_e5" if bb == "qwen" else f"{E5_DAY}/fl_af_s{s}_e5"
        return {"real": (r, "original"), "sym": (r, "fixed"), "gen": (r, GEN)}
    if st == "base":
        if bb == "af3":
            r = "2026-12-20/af_nt_base"; return {"real": (r, "original"), "sym": (r, "fixed"), "gen": (r, GEN)}
        return {"real": ("2026-09-01/234052_*", "original"), "sym": ("2026-12-21/fx_base", "fixed"),
                "gen": ("2026-12-21/cal_qa_base", "fixed")}
    if bb == "af3":
        r = f"2026-12-29/fl_af_s{s}" if st == "Flip" else f"2026-12-20/af_nt_{st}_s{s}"
        return {"real": (r, "original"), "sym": (r, "fixed"), "gen": (r, GEN)}
    if st == "Flip":
        r = f"2026-12-29/fl_qa_s{s}"; return {"real": (r, "original"), "sym": (r, "fixed"), "gen": (r, GEN)}
    sym = f"2026-12-21/fx_IT_s{s}" if st == "IT" else f"2026-11-25/fx_Sym_s{s}_d1"
    gen = f"2026-11-25/gl_{st}_s{s}_g1" if (st == "IT" or s == 1) else f"2026-12-29/gl_Sym_s{s}_g1"
    return {"real": (QR[st][s - 1], "original"), "sym": (sym, "fixed"), "gen": (gen, "fixed")}

def f1(P, keys, labs):
    out = []
    for t in UNSEEN:
        ks = [k for k in keys if k[0][0] == t]; cl = labs[t]; s = 0
        for c in cl:
            tp = sum(P[k] == c and k[0][2] == c for k in ks); fp = sum(P[k] == c and k[0][2] != c for k in ks)
            fn = sum(P[k] != c and k[0][2] == c for k in ks); s += 2 * tp / (2 * tp + fp + fn) if tp else 0
        out.append(s / len(cl))
    return mean(out)

def agree(A, B, keys, labs):
    ks = [k for k in keys if A[k] in labs[k[0][0]] and B[k] in labs[k[0][0]]]
    return sum(A[k] == B[k] for k in ks) / len(ks), len(ks) / len(keys)

def main():
  for bb in ("qwen", "af3"):
    print(f"\n##### {bb}")
    D = {(st, s): {n: load(*v, UNSEEN) for n, v in ck(bb, st, s).items()} for st in ("IT", "Sym", "Flip") for s in (1, 2, 3)}
    keys = sorted(set.intersection(*[set(p) for d in D.values() for p in d.values()]))
    labs = {}
    for (t, _, g), _ in keys: labs.setdefault(t, set()).add(g)
    for st in ("IT", "Sym", "Flip"):
        print(f"{st}")
        for s in (1, 2, 3):
            d = D[(st, s)]
            fs = " ".join(f"{n}={f1(d[n], keys, labs):.3f}" for n in ("real", "sym", "gen"))
            ag = " ".join(f"{a}-{b}={agree(d[a], d[b], keys, labs)[0]:.0%}(on {agree(d[a], d[b], keys, labs)[1]:.0%})" for a, b in (("real", "gen"), ("real", "sym"), ("sym", "gen")))
            print(f"  s{s} F1 {fs} | agree {ag}")
        for n in ("real", "sym", "gen"):
            sa = [agree(D[(st, a)][n], D[(st, b)][n], keys, labs)[0] for a, b in itertools.combinations((1, 2, 3), 2)]
            print(f"  seed-vs-seed agreement under {n}: {mean(sa):.0%} ({' '.join(f'{x:.0%}' for x in sa)})")


if __name__ == "__main__":
    main()
