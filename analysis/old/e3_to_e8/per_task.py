"""Qwen2-Audio macro F1 per unseen task and naming (strict: off-list answers are wrong), seed means.
Usage: python3 analysis/old/e3_to_e8/per_task.py
"""
import glob, json, os
from statistics import mean

M = "/home/aneeraj/training/symbol_training/metrics"
TASKS = ["ravdess_song", "skit_s2i", "minds14_fr", "minds14_ko"]
GEN = "fixed_generic_shuf1"
Q = {
    "Pre-trained": {"real": [("2026-09-01/234052_*", "original")], "symbols": [("2026-12-21/fx_base", "fixed")],
                    "label1": [("2026-12-21/cal_qa_base", "fixed")]},
    "IT": {"real": [("2026-09-01/235158_*", "original"), ("2026-09-01/235236_*", "original"), ("2026-09-02/092914_*", "original")],
           "symbols": [(f"2026-12-21/fx_IT_s{s}", "fixed") for s in (1, 2, 3)],
           "label1": [(f"2026-11-25/gl_IT_s{s}_g1", "fixed") for s in (1, 2, 3)]},
    "DefCheck": {"real": [(f"2026-11-25/fx_A2_s{s}_d1", "original") for s in (1, 2, 3)],
                 "symbols": [(f"2026-11-25/fx_A2_s{s}_d1", "fixed") for s in (1, 2, 3)],
                 "label1": [(f"2026-11-25/gl_A2_s{s}_g1", "fixed") for s in (1, 2, 3)]},
    "Sym": {"real": [("2026-09-02/092928_*", "original"), ("2026-09-02/093100_*", "original"), ("2026-09-02/093251_*", "original")],
            "symbols": [(f"2026-11-25/fx_Sym_s{s}_d1", "fixed") for s in (1, 2, 3)],
            "label1": [("2026-11-25/gl_Sym_s1_g1", "fixed")]},
    "Mixed": {"real": [("2026-11-28/nt_A0sym", "original")], "symbols": [("2026-11-28/nt_A0sym", "fixed")],
              "label1": [("2026-11-28/nt_A0sym", GEN)]},
}


def macro_f1(golds, preds):
    classes = sorted(set(golds))
    f = []
    for c in classes:
        tp = sum(g == c and p == c for g, p in zip(golds, preds))
        fp = sum(g != c and p == c for g, p in zip(golds, preds))
        fn = sum(g == c and p != c for g, p in zip(golds, preds))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return mean(f)


def run_f1(pattern, mode):
    d = glob.glob(os.path.join(M, pattern))
    if len(d) != 1:
        return None
    f = glob.glob(os.path.join(d[0], "*_p.json"))
    if not f:
        return None
    by = {t: ([], []) for t in TASKS}
    for x in json.load(open(f[0])):
        if x["dataset_type"] in by and x["validation_mode"] == mode:
            by[x["dataset_type"]][0].append(str(x["true_label"]).strip().lower())
            by[x["dataset_type"]][1].append(str(x["predicted_label"]).strip().lower())
    return {t: macro_f1(*v) for t, v in by.items() if v[0]}


def main():
    print(f"{'recipe':12} {'naming':8} {'seeds':>5} " + " ".join(f"{t[:10]:>10}" for t in TASKS) + "    avg")
    for r, namings in Q.items():
        for n, srcs in namings.items():
            res = [x for x in (run_f1(*s) for s in srcs) if x and len(x) == len(TASKS)]
            if not res:
                print(f"{r:12} {n:8} missing")
                continue
            per = {t: mean(x[t] for x in res) for t in TASKS}
            print(f"{r:12} {n:8} {len(res):5d} " + " ".join(f"{per[t]:10.3f}" for t in TASKS) + f"  {mean(per.values()):.3f}")


if __name__ == "__main__":
    main()
