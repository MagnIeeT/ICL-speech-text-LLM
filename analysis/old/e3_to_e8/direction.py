"""Direction test: do real names steer changed answers the same way across strategies,
more than a meaningless renaming does?

For each checkpoint and class c: pull_real(c) = (picks of c with real names - picks with
label1) / gold(c), and the control pull_sym(c) = same with symbols instead of real names.
If the word meaning steers answers, pull_real should agree ACROSS strategies (correlation
between checkpoints of different strategies) much more than pull_sym does.
Items with any off-list answer are excluded. 'hard' restricts to items that at least one
checkpoint of another strategy gets wrong under label1.

Usage:  python analysis/old/e3_to_e8/direction.py
"""
import itertools
from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from difficulty import AF3, MA, MQ, QWEN, UNSEEN, load


def pulls(strategies, tasks, hard_only):
    ck = [(s, {n: load(r, m, tasks) for n, (r, m) in c.items()}) for s, lst in strategies.items() for c in lst]
    keys = sorted(set.intersection(*[set(p[n]) for _, p in ck for n in p]))
    labels = defaultdict(set)
    for (t, _, g), _ in keys:
        labels[t].add(g)
    classes = sorted({(t, g) for (t, _, g), _ in keys})
    out = []
    for i, (s, p) in enumerate(ck):
        others = [q for s2, q in ck if s2 != s]
        cr, cs, cg, gold = Counter(), Counter(), Counter(), Counter()
        for k in keys:
            (t, _, g), _ = k
            a = [p[n][k] for n in ("real", "sym", "gen")]
            if any(v not in labels[t] for v in a):
                continue
            if hard_only and all(q["gen"][k] == g for q in others):
                continue
            gold[(t, g)] += 1
            cr[(t, a[0])] += 1
            cs[(t, a[1])] += 1
            cg[(t, a[2])] += 1
        keep = [c for c in classes if gold[c] >= 10]
        # 0,1: pull vs label1 (real, symbols); 2,3,4: over-prediction vs gold (real, symbols, label1)
        out.append((s, {c: ((cr[c] - cg[c]) / gold[c], (cs[c] - cg[c]) / gold[c], (cr[c] - gold[c]) / gold[c],
                            (cs[c] - gold[c]) / gold[c], (cg[c] - gold[c]) / gold[c]) for c in keep}))
    return out


def report(name, strategies, tasks):
    print(f"\n{name}")
    for hard in (False, True):
        P = pulls(strategies, tasks, hard)
        R = defaultdict(list)
        for (s1, a), (s2, b) in itertools.combinations(P, 2):
            if s1 == s2:
                continue
            cs = sorted(set(a) & set(b))
            if len(cs) < 4:
                continue
            for j in range(5):
                R[j].append(np.corrcoef([a[c][j] for c in cs], [b[c][j] for c in cs])[0, 1])
        tag = "hard items" if hard else "all items "
        if not R:
            print(f"  {tag}: too few classes"); continue
        f = lambda j: f"{mean(R[j]):+.2f}"
        print(f"  {tag} pairs={len(R[0])}  pull vs label1: real {f(0)} sym {f(1)}  |  over-prediction vs gold: real {f(2)} sym {f(3)} label1 {f(4)}")


if __name__ == "__main__":
    report("Qwen2-Audio, unseen tasks", QWEN, UNSEEN)
    report("AF3, unseen tasks", AF3, UNSEEN)
    report("Qwen2-Audio, MELD", MQ, ["meld_emotion"])
    report("AF3, MELD", MA, ["meld_emotion"])
