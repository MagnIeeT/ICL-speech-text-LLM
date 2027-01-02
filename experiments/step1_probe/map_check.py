"""Quick check without a GPU: can a small map, learned on English, predict the teacher's last-token state from the state of the model?

Map: ridge regression from (state of the model - its average) to (state of the teacher - its average), learned on English validation clips with symbols.
Its strength is chosen on English test clips. Compared with the average shift, which is the same map with slope 1.
  explained   % of the clip's own difference (what the average shift misses) that the map predicts. 0 = no better than the average shift.
  right class % of clips whose state is nearest to the centre of its own class, centres from the teacher's states of the other clips of that task.

  python experiments/step1_probe/map_check.py STATES_JSON_FOLDER LAYER_FOLDER LAYER OUT.json     LAYER_FOLDER: map_MODEL_L{LAYER}.npy
"""
import json, sys
import numpy as np
from scoring import answer_class

saved, folder, layer, dest = sys.argv[1:5]; A, B = "qa_IT_s1", "qa_Sym_s1"
RA, RB = (json.load(open(f"{saved}/{m}.json")) for m in (A, B)); XA, XB = (np.load(f"{folder}/map_{m}_L{layer}.npy").astype("float64") for m in (A, B))
key = lambda r: (r["task"], r["clip"], r["prompt"]); ia, ib = ({key(r): i for i, r in enumerate(R)} for R in (RA, RB))
assert len(RA) == len(XA) and len(RB) == len(XB) and set(ia) == set(ib)
keys = sorted(ia); X, Y = XA[[ia[k] for k in keys]], XB[[ib[k] for k in keys]]
gold = np.array([RA[ia[k]]["gold"] for k in keys]); split = np.array([RA[ia[k]]["split"] for k in keys]); task, prompt = (np.array([k[i] for k in keys]) for i in (0, 2))
okA, okB = (np.array([answer_class(R[i[k]]["raw"], k[0], k[2]) for k in keys]) == gold for R, i in ((RA, ia), (RB, ib)))
sel = lambda t, ps, s=None: np.flatnonzero((task == t) & np.isin(prompt, ps) & ((split == s) if s else True))


def learn(tr, strength):
    mx, my = X[tr].mean(0), Y[tr].mean(0); D = X[tr] - mx; K = D @ D.T
    W = np.linalg.solve(K + strength * np.trace(K) / len(tr) * np.eye(len(tr)), Y[tr] - my)
    return lambda te: my + (X[te] - mx) @ D.T @ W, lambda te: X[te] + my - mx


def explained(f, avg, te): return 100 * (1 - ((Y[te] - f(te)) ** 2).sum() / ((Y[te] - avg(te)) ** 2).sum())


def nearest(Z, te):
    """% of the clips whose state Z is nearest (cosine) to the centre of its class."""
    use = te[okB[te]]; classes = sorted(set(gold[use])); mean = Y[te].mean(0); hit = []
    S = {c: Y[use[gold[use] == c]].sum(0) for c in classes}; n = {c: (gold[use] == c).sum() for c in classes}; inside = set(use.tolist())
    for z, i in zip(Z, te):
        best, name = -2, None
        for c in classes:
            own = c == gold[i] and i in inside                                 # leave the clip itself out
            if n[c] - own < 1: continue
            m = (S[c] - (Y[i] if own else 0)) / (n[c] - own) - mean; v = z - mean; s = m @ v / np.linalg.norm(m) / np.linalg.norm(v)
            if s > best: best, name = s, c
        hit.append(name == gold[i])
    return np.array(hit)


both, grid = ["symbols1", "symbols2"], [.003, .01, .03, .1, .3, 1, 3, 10]
tr, dev = sel("minds14_en", both, "validation"), sel("minds14_en", both, "test")
best = max(grid, key=lambda g: explained(*learn(tr, g), dev)); f, avg = learn(tr, best)
o = learn(sel("minds14_en", ["symbols1"], "validation"), best)
out = dict(strength=best, english_same=explained(f, avg, dev), english_other=explained(*o, sel("minds14_en", ["symbols2"], "test")))
print(f"== layer {layer}, strength {best} | explained: English, same symbols {explained(f, avg, dev):.0f}%, English, symbols not learned {explained(*o, sel('minds14_en', ['symbols2'], 'test')):.0f}%")
for t in ("minds14_fr", "minds14_ko"):
    for p in both:
        te = sel(t, [p]); fix = okB[te] & ~okA[te]; H = {"IT": X[te], "IT + average": avg(te), "IT + map": f(te), "Sym": Y[te]}
        N = {k: nearest(z, te) for k, z in H.items()}
        out[f"{t}|{p}"] = dict(clips=int(fix.sum()), explained=explained(f, avg, te), right={k: 100 * float(v[fix].mean()) for k, v in N.items()}, right_all={k: 100 * float(v.mean()) for k, v in N.items()})
        print(f"  {t} {p}: explained {explained(f, avg, te):.0f}%, on the {fix.sum()} clips only Sym gets right {explained(f, avg, te[fix]):.0f}% | right class there: " + ", ".join(f"{k} {100 * v[fix].mean():.0f}%" for k, v in N.items())
              + " | all clips: " + ", ".join(f"{k} {100 * v.mean():.0f}%" for k, v in N.items()))
json.dump(out, open(dest, "w"), indent=1)
