"""Part A, step 2: can the right class be read from the hidden states when the answer is wrong?

One linear probe per layer, trained on English clips, tested on French and Korean (same 14 classes).
Layer and strength are chosen on English only, on other clips and, for symbols and label1..N, other names than in training.
CPU only.   python experiments/step1_probe/probe.py DIR OUT.json NAME [NAME ...]      names as in save_states.py
The first name is the model under study: "on its wrong clips" always means the clips that this model gets wrong.
Writes OUT.json and, with the probe's answer for every clip, OUT_answers.json.
"""
import json, os, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scoring import answer_class

STRENGTH, SHUFFLES, TEST = (1e-4, 1e-3, 1e-2), 20, ("minds14_fr", "minds14_ko")
SETS = {"symbols": ("symbols1", "symbols2"), "labels": ("labels1", "labels2"), "names": ("names",)}   # the first set is used for testing
acc = lambda y, p: 100 * float(np.mean(y == p))


def f1(y, p):
    classes = sorted(set(y)); p = np.where(np.isin(p, classes), p, "not listed")
    return 100 * f1_score(y, p, labels=classes, average="macro", zero_division=0)


class Probe:
    """Logistic regression for several strengths. The states are first rotated to as many dimensions as there are clips: same
    solution, much faster."""
    def __init__(self, X, strengths=STRENGTH):
        self.scale = StandardScaler().fit(X); Z = self.scale.transform(X)
        self.axes = np.linalg.svd(Z, full_matrices=False)[2]; self.Z, self.strengths = Z @ self.axes.T, strengths

    def fit(self, y):
        self.models = [LogisticRegression(C=c, max_iter=2000).fit(self.Z, y) for c in self.strengths]; return self

    def predict(self, X, i=0): return self.models[i].predict(self.scale.transform(X) @ self.axes.T)


def ci(ok, rng):
    """Share of True in % with a 95% bootstrap interval over clips."""
    b = rng.choice(ok, (2000, len(ok))).mean(1)
    return [round(100 * float(v), 1) for v in (ok.mean(), *np.percentile(b, [2.5, 97.5]))]


def load(folder, name):
    """Rows and states of a model; label1..N is saved in its own files."""
    parts = [n for n in (name, name + "_labels") if os.path.exists(f"{folder}/{n}.json")]
    R = [(r, p, i) for p, n in enumerate(parts) for i, r in enumerate(json.load(open(f"{folder}/{n}.json")))]
    for r, _, _ in R: r["answer"] = answer_class(r["raw"], r["task"], r["prompt"])      # scored as in the first paper
    H = [np.load(f"{folder}/{n}.npy", mmap_mode="r") for n in parts]
    col = {k: np.array([r[k] for r, _, _ in R]) for k in ("task", "split", "prompt", "gold", "answer", "clip")}
    part, row = np.array([p for _, p, _ in R]), np.array([i for _, _, i in R])

    def X(idx, l):
        out = np.empty((len(idx), H[0].shape[2]), np.float32)
        for p, h in enumerate(H): m = part[idx] == p; out[m] = h[row[idx][m], l]
        return out
    return col, X, H[0].shape[1]


def study(data, kind, wrong=None):
    """wrong: {task: clips the studied model gets wrong}, None = of this model."""
    col, X, L = data; rng = np.random.default_rng(0); sets = SETS[kind]; gold = col["gold"]
    sel = lambda task, **q: np.flatnonzero(np.all([col["task"] == task] + [col[k] == v for k, v in q.items()], axis=0))

    # 1. choose layer and strength on English: train on one split and set of names, score on the other split and set
    pairs = [(sel("minds14_en", split=a, prompt=s), sel("minds14_en", split=b, prompt=t))
             for a, b in (("validation", "test"), ("test", "validation")) for s in sets for t in sets if s != t or len(sets) == 1]
    dev = np.zeros((L, len(STRENGTH), 2))
    for l in range(L):
        for tr, te in pairs:
            m, xt = Probe(X(tr, l)).fit(gold[tr]), X(te, l)
            for i in range(len(STRENGTH)):
                p = m.predict(xt, i); dev[l, i] += np.array([f1(gold[te], p), acc(gold[te], p)]) / len(pairs)
    layer, k = np.unravel_index(dev[:, :, 0].argmax(), dev.shape[:2])

    # 2. train on all English clips, test on French and Korean
    tr = np.concatenate([sel("minds14_en", prompt=s) for s in sets]); en = sel("minds14_en", prompt=sets[0]); y = gold[tr]
    final = [Probe(X(tr, l), (STRENGTH[dev[l, :, 0].argmax()],)).fit(y) for l in range(L)]
    clips, first, where = np.unique(col["clip"][tr], return_index=True, return_inverse=True)
    shuffled, lucky = Probe(X(tr, layer), (STRENGTH[k],)), {t: [] for t in TEST}                     # one wrong class per clip
    tests = {t: sel(t, prompt=sets[0]) for t in TEST}; xs = {t: X(i, layer) for t, i in tests.items()}
    for _ in range(SHUFFLES):
        shuffled.fit(rng.permutation(y[first])[where])
        for t in TEST: lucky[t].append(shuffled.predict(xs[t]) == gold[tests[t]])
    out, answers = {}, {}
    for t, te in tests.items():
        g, a, c = gold[te], col["answer"][te], col["clip"][te]; w = set(c[a != g]) if wrong is None else wrong[t]
        bad, p, tt = np.isin(c, list(w)), final[layer].predict(xs[t]), col["split"][te] == "test"; ok, hit = a == g, p == g
        answers[t] = dict(zip(c.tolist(), p.tolist()))
        out[t] = dict(clips=len(te), answer_acc=round(acc(g, a), 1), probe_acc=round(acc(g, p), 1), answer_f1=round(f1(g, a), 1),
                      answer_f1_test_split=round(f1(g[tt], a[tt]), 1), probe_f1=round(f1(g, p), 1),
                      both_right=int((ok & hit).sum()), only_answer_right=int((ok & ~hit).sum()), only_probe_right=int((~ok & hit).sum()), both_wrong=int((~ok & ~hit).sum()),
                      wrong_clips=int(bad.sum()), answer_right_on_wrong=ci(ok[bad], rng), probe_right_on_wrong=ci(hit[bad], rng),
                      shuffled_right_on_wrong=round(100 * float(np.mean([h[bad] for h in lucky[t]])), 1),
                      probe_f1_per_layer=[round(f1(g, m.predict(X(te, l))), 1) for l, m in enumerate(final)], _w=w)
    english = dict(clips=len(en), answer_acc=round(acc(gold[en], col["answer"][en]), 1), answer_f1=round(f1(gold[en], col["answer"][en]), 1),
                   probe_acc=round(float(dev[layer, k, 1]), 1), probe_f1=round(float(dev[layer, k, 0]), 1),      # on held-out clips
                   probe_f1_per_layer=[round(float(v), 1) for v in dev[:, :, 0].max(1)])
    return dict(layer=int(layer) + 1, layers=L, strength=STRENGTH[k], english=english, tasks=out), answers


def main():
    folder, dest, names = sys.argv[1], sys.argv[2], sys.argv[3:]; res, said, wrong = {}, {}, {}
    for name in names:
        data = load(folder, name)
        for kind in [k for k in SETS if SETS[k][0] in data[0]["prompt"]]:
            r, said[f"{name}|{kind}"] = study(data, kind, wrong.get("symbols" if kind == "names" else kind))
            for t in TEST: wrong.setdefault(kind, {})[t] = r["tasks"][t].pop("_w")
            res[f"{name}|{kind}"] = r; e = r["english"]
            print(f"\n{name}, {kind}: layer {r['layer']} of {r['layers']} | English accuracy: answer {e['answer_acc']}, probe on held-out clips {e['probe_acc']}", flush=True)
            for t, x in r["tasks"].items():
                print(f"  {t}: accuracy answer {x['answer_acc']}, probe {x['probe_acc']} | F1 {x['answer_f1']}, {x['probe_f1']} | both right {x['both_right']}, only answer "
                      f"{x['only_answer_right']}, only probe {x['only_probe_right']}, both wrong {x['both_wrong']} | on the {x['wrong_clips']} clips {names[0]} gets wrong, "
                      f"% right: answer {x['answer_right_on_wrong']}, probe {x['probe_right_on_wrong']}, shuffled {x['shuffled_right_on_wrong']}", flush=True)
    json.dump(res, open(dest, "w"), indent=1); json.dump(said, open(dest.replace(".json", "_answers.json"), "w"))


if __name__ == "__main__":
    main()
