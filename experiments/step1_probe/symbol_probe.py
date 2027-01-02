"""Does the hidden state before the answer hold the right symbol, also when the answer is wrong? CPU only.

Uses the states of shuffled_states.py, where the class says nothing about the symbol. Per layer, two linear probes: one for the symbol of the right class and,
on the same states, one for the class. Both are trained on English and tested on French and Korean. English is scored on clips that the probe did not see
(trained on one split, tested on the other). The strength is chosen on English. Chance for the symbol is about 7%.
On wrong answers we count if the symbol probe finds the right symbol, the symbol that the model wrote, or another one.
Controls: the symbol guessed from the class alone, and a probe trained with mixed symbols; both must stay near chance.

  python experiments/step1_probe/symbol_probe.py DIR OUT.json NAME [NAME ...]
"""
import json, os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe import Probe, STRENGTH

LAYERS, EN, TEST = (4, 8, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 24, 26, 28, 30, 32), "minds14_en", ("minds14_fr", "minds14_ko")
pct = lambda v: round(100 * float(np.mean(v)), 1) if len(v) else None


def main():
    folder, dest, names = sys.argv[1], sys.argv[2], sys.argv[3:]; res, guesses = {}, {}
    for name in names:
        R = json.load(open(f"{folder}/{name}.json")); H = np.load(f"{folder}/{name}.npy", mmap_mode="r"); assert len(R) == len(H)
        task, split, clip, right, said, gold, answer = (np.array([r[k] for r in R]) for k in ("task", "split", "clip", "right", "said", "gold", "answer")); ok = answer == gold
        en = np.flatnonzero(task == EN); parts = [en[split[en] == s] for s in ("validation", "test")]; tests = {t: np.flatnonzero(task == t) for t in TEST}
        assert not set(clip[parts[0]]) & set(clip[parts[1]]) and not set(clip[en]) & set(clip[task != EN]), "the same recording in training and test"
        mixed = np.random.default_rng(0).permutation(right[en])

        def one(l):
            X = lambda i: np.asarray(H[i, l - 1], np.float32); out, pred = {}, {}
            folds = [(Probe(X(tr)), te, tr, X(te)) for tr, te in (parts, parts[::-1])]; full = Probe(X(en)); xt = {t: X(i) for t, i in tests.items()}
            for what, y in (("symbol", right), ("class", gold)):
                P = [np.empty(len(R), y.dtype) for _ in STRENGTH]
                for m, te, tr, x in folds:
                    m.fit(y[tr])
                    for k in range(len(STRENGTH)): P[k][te] = m.predict(x, k)
                k = int(np.argmax([(p[en] == y[en]).mean() for p in P])); p = P[k]; full.strengths = (STRENGTH[k],); full.fit(y[en])
                for t, i in tests.items(): p[i] = full.predict(xt[t])
                pred[what] = p; out[what] = {t: dict(all=pct((p == y)[i]), answer_right=pct((p == y)[i][ok[i]]), answer_wrong=pct((p == y)[i][~ok[i]])) for t, i in {EN: en, **tests}.items()}
                if what == "symbol":
                    for t, i in {EN: en, **tests}.items(): w = i[~ok[i]]; out[what][t]["wrote_on_wrong"] = pct(p[w] == said[w])
            full.fit(mixed); out["control"] = {t: pct(full.predict(xt[t]) == right[i]) for t, i in tests.items()}
            return out, pred
        with ThreadPoolExecutor(int(os.environ.get("JOBS", 4))) as pool: done = dict(zip(LAYERS, pool.map(one, LAYERS)))

        usual = {c: max(set(right[en][gold[en] == c]), key=list(right[en][gold[en] == c]).count) for c in set(gold[en])}      # best guess from the class alone
        counts = {t: dict(answers=len(i), wrong=int((~ok[i]).sum()), accuracy=pct(ok[i]), symbol_from_class=pct([usual.get(gold[j]) == right[j] for j in i])) for t, i in {EN: en, **tests}.items()}
        res[name] = dict(counts=counts, layers={l: done[l][0] for l in LAYERS}); guesses[name] = {l: done[l][1]["symbol"].tolist() for l in LAYERS}
        for t, c in counts.items():
            print(f"\nRESULT {name} {t}: {c['answers']} answers, {c['accuracy']}% right, {c['wrong']} wrong; symbol guessed from the class alone {c['symbol_from_class']}%\n"
                  "RESULT layer | symbol probe: all, answer right, answer wrong, finds the written symbol on wrong | class probe: all, answer wrong | mixed symbols")
            for l in LAYERS:
                s, k = done[l][0]["symbol"][t], done[l][0]["class"][t]
                print(f"RESULT {l:5} | " + " ".join(f"{v if v is not None else '-':>6}" for v in (s["all"], s["answer_right"], s["answer_wrong"], s["wrote_on_wrong"])) + f" | {k['all']:>6} {k['answer_wrong'] if k['answer_wrong'] is not None else '-':>6} | {done[l][0]['control'].get(t, '-'):>6}", flush=True)
    json.dump(res, open(dest, "w"), indent=1); json.dump(guesses, open(dest.replace(".json", "_answers.json"), "w"))


if __name__ == "__main__":
    main()
