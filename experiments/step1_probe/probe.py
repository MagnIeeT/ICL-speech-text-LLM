"""Part A, step 2: can the right class be read from the hidden states when the answer is wrong?

One linear probe per layer, trained on English clips, tested on French and Korean (same 14 classes).
Layer and strength are chosen on English only, on other clips and, for symbols, other symbols than in training.
CPU only.   python experiments/step1_probe/probe.py DIR OUT.json NAME [NAME ...]      names as in save_states.py
The first name is the model under study: "on its wrong clips" always means the clips that this model gets wrong.
"""
import json, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

STRENGTH, SHUFFLES, TEST = (1e-4, 1e-3, 1e-2), 20, ("minds14_fr", "minds14_ko")
f1 = lambda y, p: 100 * f1_score(y, p, labels=sorted(set(y)), average="macro", zero_division=0)


def fit(X, y, c): return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000)).fit(X, y)


def ci(ok, rng):
    """Share of True in % with a 95% bootstrap interval over clips."""
    b = rng.choice(ok, (2000, len(ok))).mean(1)
    return [round(100 * float(v), 1) for v in (ok.mean(), *np.percentile(b, [2.5, 97.5]))]


def study(folder, name, kind, wrong=None):
    """kind: names or symbols. wrong: {task: clips the studied model gets wrong}."""
    R = json.load(open(f"{folder}/{name}.json")); H = np.load(f"{folder}/{name}.npy", mmap_mode="r"); rng = np.random.default_rng(0)
    col = {k: np.array([r[k] for r in R]) for k in ("task", "split", "prompt", "gold", "answer", "clip")}
    sel = lambda **q: np.flatnonzero(np.all([col[k] == v for k, v in q.items()], axis=0))
    X = lambda idx, l: np.asarray(H[idx, l], dtype=np.float32)
    sets = ["names"] if kind == "names" else ["symbols1", "symbols2"]
    L, en = H.shape[1], dict(task="minds14_en")

    # 1. choose layer and strength on English: train on one split and symbol set, score on the other split and symbol set
    pairs = [(a, b, s, t) for a, b in (("validation", "test"), ("test", "validation")) for s in sets for t in sets if s != t or len(sets) == 1]
    dev = np.array([[np.mean([f1(col["gold"][te], fit(X(tr, l), col["gold"][tr], c).predict(X(te, l)))
                              for tr, te in ((sel(**en, split=a, prompt=s), sel(**en, split=b, prompt=t)) for a, b, s, t in pairs)])
                     for c in STRENGTH] for l in range(L)])
    layer, k = np.unravel_index(dev.argmax(), dev.shape)

    # 2. train on all English clips, test on French and Korean with the first symbol set (the one of the paper)
    tr = np.concatenate([sel(**en, prompt=s) for s in sets]); y = col["gold"][tr]; out = {}
    final = [fit(X(tr, l), y, STRENGTH[dev[l].argmax()]) for l in range(L)]
    clips, where = np.unique(col["clip"][tr], return_inverse=True); gold_of = y[np.unique(where, return_index=True)[1]]
    shuffled = [fit(X(tr, layer), rng.permutation(gold_of)[where], STRENGTH[k]) for _ in range(SHUFFLES)]   # one wrong class per clip
    for t in TEST:
        te = sel(task=t, prompt=sets[0]); g = col["gold"][te]; a = col["answer"][te]
        w = {c for c, x, z in zip(col["clip"][te], g, a) if x != z} if wrong is None else wrong[t]
        bad = np.isin(col["clip"][te], list(w)); p = final[layer].predict(X(te, layer)); tt = col["split"][te] == "test"
        out[t] = dict(clips=len(te), answer_f1=round(f1(g, a), 1), answer_f1_test_split=round(f1(g[tt], a[tt]), 1), probe_f1=round(f1(g, p), 1),
                      probe_f1_per_layer=[round(f1(g, m.predict(X(te, l))), 1) for l, m in enumerate(final)],
                      wrong_clips=int(bad.sum()), answer_right_on_wrong=ci((a == g)[bad], rng), probe_right_on_wrong=ci((p == g)[bad], rng),
                      shuffled_right_on_wrong=round(100 * float(np.mean([(m.predict(X(te, layer)) == g)[bad] for m in shuffled])), 1), _w=w)
    return dict(layer=int(layer) + 1, layers=L, strength=STRENGTH[k], english_f1_per_layer=[round(float(v), 1) for v in dev.max(1)], tasks=out)


def main():
    folder, dest, names = sys.argv[1], sys.argv[2], sys.argv[3:]; res, wrong = {}, None
    for name in names:
        for kind in ("symbols", "names"):
            r = study(folder, name, kind, wrong)
            if wrong is None: wrong = {t: r["tasks"][t]["_w"] for t in TEST}       # first model, symbol prompt
            for t in TEST: r["tasks"][t].pop("_w")
            res[f"{name}|{kind}"] = r
            print(f"\n{name}, {kind} prompt: layer {r['layer']} of {r['layers']}")
            for t, x in r["tasks"].items():
                print(f"  {t}: F1 answer {x['answer_f1']} (test split {x['answer_f1_test_split']}), probe {x['probe_f1']} | on the {x['wrong_clips']} clips "
                      f"{names[0]} gets wrong with symbols, % right: answer {x['answer_right_on_wrong']}, probe {x['probe_right_on_wrong']}, shuffled {x['shuffled_right_on_wrong']}")
    json.dump(res, open(dest, "w"), indent=1)


if __name__ == "__main__":
    main()
