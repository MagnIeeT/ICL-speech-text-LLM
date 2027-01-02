"""Does the map of map_check.py learn the symbols of its training lists? CPU only.

Same number of English training pairs (one per clip), but the clips use one symbol list or are split over two. Score: % of the clip's own difference that the map
predicts beyond the average shift (the same average shift, from all pairs, for every row). Two-list rows: mean of 5 random splits.

  python experiments/step1_probe/lists_check.py STATES_JSON_FOLDER LAYER_FOLDER LAYER OUT.json
"""
import json, sys
import numpy as np

saved, folder, layer, dest = sys.argv[1:5]; A, B = "qa_IT_s1", "qa_Sym_s1"; one, two = "symbols1", "symbols2"
RA, RB = (json.load(open(f"{saved}/{m}.json")) for m in (A, B)); XA, XB = (np.load(f"{folder}/map_{m}_L{layer}.npy").astype("float64") for m in (A, B))
at = {(r["task"], r["clip"], r["prompt"]): i for i, r in enumerate(RB)}; X, Y = XA, XB[[at[r["task"], r["clip"], r["prompt"]] for r in RA]]
row = {(r["task"], r["clip"], r["prompt"]): i for i, r in enumerate(RA)}
clips = lambda t, s=None: [r["clip"] for r in RA if r["task"] == t and r["prompt"] == one and (s is None or r["split"] == s)]
pick = lambda t, c, p: np.array([row[t, k, q] for k, q in zip(c, [p] * len(c) if isinstance(p, str) else p)])
EN = "minds14_en"; train, test = clips(EN, "validation"), clips(EN, "test"); every = np.concatenate([pick(EN, train, one), pick(EN, train, two)]); shift = (Y[every] - X[every]).mean(0)
places = {f"English, list {p[-1]}": pick(EN, test, p) for p in (one, two)} | {f"{n}, list {p[-1]}": pick(t, clips(t), p) for t, n in (("minds14_fr", "French"), ("minds14_ko", "Korean")) for p in (one, two)}


def score(tr, strength=0.1):
    mx, my = X[tr].mean(0), Y[tr].mean(0); D = X[tr] - mx; K = D @ D.T; W = np.linalg.solve(K + strength * np.trace(K) / len(tr) * np.eye(len(tr)), Y[tr] - my)
    return [100 * (1 - ((Y[te] - my - (X[te] - mx) @ D.T @ W) ** 2).sum() / ((Y[te] - X[te] - shift) ** 2).sum()) for te in places.values()]


rng = np.random.default_rng(0); split = lambda: np.where(rng.permutation(len(train)) % 2 == 0, one, two)
res = {"list 1 only": score(pick(EN, train, one)), "list 2 only": score(pick(EN, train, two)), "both lists, same number of pairs": np.mean([score(pick(EN, train, split())) for _ in range(5)], 0).tolist(), "both lists, all pairs": score(every)}
print(f"== layer {layer}   " + " | ".join(places))
for k, v in res.items(): print(f"  {k:34}" + "  ".join(f"{x:5.0f}" for x in v))
json.dump(dict(places=list(places), pairs=len(train), rows=res), open(dest, "w"), indent=1)
