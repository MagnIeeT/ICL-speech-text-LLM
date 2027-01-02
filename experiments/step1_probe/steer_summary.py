"""Steering in numbers: F1, accuracy, fixed and broken clips for every layer, strength and kind of shift. CPU only.
Files with average,random or with map,mixed. The setting is chosen by F1 on English. For every setting: 95% bootstrap intervals over clips of the gain in F1
over no change and over the control, and the number of right answers per class.

  python experiments/step1_probe/steer_summary.py OUT.json STEER.json [STEER.json ...]
"""
import json, sys
import numpy as np
from probe import f1

dest, files = sys.argv[1], sys.argv[2:]; D, base = {}, None
for f in files:
    for r in json.load(open(f)): D.setdefault((r["shift"], r["layer"], r["strength"]), {}).setdefault(r["task"], {})[r["clip"]] = (r["gold"], r["answer"])
none = D[("none", None, 0)]; out = dict(settings=[], chosen={}, detail={}); main, control = ("map", "mixed") if any(k[0] == "map" for k in D) else ("average", "random")
for (kind, layer, s), tasks in D.items():
    for t, x in tasks.items():
        g, v = (np.array(z) for z in zip(*x.values())); b = np.array([none[t][c][1] for c in x]); w = b != g
        out["settings"].append(dict(shift=kind, layer=layer, strength=s, task=t, clips=len(g), f1=round(f1(g, v), 5), accuracy=round(100 * float((v == g).mean()), 2),
                                    wrong_before=int(w.sum()), fixed=int((v == g)[w].sum()), right_before=int((~w).sum()), broken=int((v != g)[~w].sum())))
best = max((r for r in out["settings"] if r["task"] == "minds14_en" and r["shift"] == main), key=lambda r: r["f1"])


def detail(layer, strength):
    res, rng = dict(layer=layer, strength=strength), np.random.default_rng(0)
    for t in none:
        c = list(none[t]); g = np.array([none[t][k][0] for k in c]); a, r, b = (np.array([d[t][k][1] for k in c]) for d in (D[(main, layer, strength)], D[(control, layer, strength)], none))
        boot = np.array([[f1(g[i], a[i]) - f1(g[i], b[i]), f1(g[i], a[i]) - f1(g[i], r[i])] for i in (rng.integers(0, len(g), len(g)) for _ in range(1000))])
        ci = lambda k, d: [round(float(d), 2), *(round(float(q), 2) for q in np.percentile(boot[:, k], [2.5, 97.5]))]
        res[t] = dict(over_no_shift=ci(0, f1(g, a) - f1(g, b)), over_random=ci(1, f1(g, a) - f1(g, r)),
                      classes={k: [int((g == k).sum()), int(((b == g) & (g == k)).sum()), int(((a == g) & (g == k)).sum())] for k in sorted(set(g))})
    return res


out["chosen"] = detail(best["layer"], best["strength"])
if main == "map": out["detail"] = {k[1]: detail(*k[1:]) for k in D if k[0] == main}
json.dump(out, open(dest, "w"), indent=1); print("chosen on English:", best["layer"], best["strength"])
