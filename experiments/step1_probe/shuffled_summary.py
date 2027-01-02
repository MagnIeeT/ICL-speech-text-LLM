"""Shuffled symbols in numbers, CPU only: the symbol probe on wrong answers with intervals, and what changes when one clip gets other symbols.

Intervals: 95% bootstrap over clips, not answers, because each clip was asked several times.
Votes: each clip has one answer (class) per round; the class with the most votes wins, a tie goes to the earliest round. One list = mean over the rounds.

  python experiments/step1_probe/shuffled_summary.py FOLDER OUT.json NAME [NAME ...]      FOLDER holds shuffled_NAME.json and symbol_probe_NAME(_answers).json
"""
import json, os, sys
from collections import Counter
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe import f1

TASKS, LAYERS = ("minds14_en", "minds14_fr", "minds14_ko"), ("15", "16", "17", "20", "21")


def interval(f, n, rng, times=1000):
    return [round(float(v), 1) for v in np.percentile([f(rng.integers(0, n, n)) for _ in range(times)], [2.5, 97.5])]


folder, dest, names = sys.argv[1], sys.argv[2], sys.argv[3:]; res = {}
for name in names:
    R = json.load(open(f"{folder}/shuffled_{name}.json")); P = json.load(open(f"{folder}/symbol_probe_{name}.json"))[name]; G = json.load(open(f"{folder}/symbol_probe_{name}_answers.json"))[name]; rng = np.random.default_rng(0)
    K = 1 + max(r["round"] for r in R); res[name] = {}
    for t in TASKS:
        at = [i for i, r in enumerate(R) if r["task"] == t]; n = len(at) // K; I = np.array(at).reshape(n, K) if len({R[i]["round"] for i in at[:K]}) == K else np.array([[i for i in at if R[i]["round"] == k] for k in range(K)]).T
        assert all(len({R[i]["clip"] for i in row}) == 1 for row in I)
        a, right, said = (np.array([[R[i][k] for i in row] for row in I]) for k in ("answer", "right", "said")); g = np.array([R[row[0]]["gold"] for row in I]); ok = a == g[:, None]
        vote = np.array([next(x for x in row if Counter(row)[x] == max(Counter(row).values())) for row in a])
        one = lambda s: np.mean([f1(g[s], a[s, k]) for k in range(K)]); gain = lambda s: f1(g[s], vote[s]) - one(s); all_ = np.arange(n)
        probe = {}
        for l in LAYERS:
            p = np.array(G[l])[I]; share = lambda hit: [round(100 * float(hit[~ok].mean()), 1)] + interval(lambda s: 100 * hit[s][~ok[s]].mean(), n, rng)
            probe[l] = dict(right_symbol_on_wrong=share(p == right), written_symbol_on_wrong=share(p == said), right_symbol_on_right=round(100 * float((p == right)[ok].mean()), 1),
                            class_on_wrong=P["layers"][l]["class"][t]["answer_wrong"], class_all=P["layers"][l]["class"][t]["all"])
        res[name][t] = dict(clips=n, rounds=K, accuracy=round(100 * ok.mean(), 1), wrong=int((~ok).sum()), probe=probe,
                            clips_right_in_rounds=[int((ok.sum(1) == k).sum()) for k in range(K + 1)],
                            one_list=dict(f1=round(one(all_), 1), accuracy=round(100 * ok.mean(), 1)), vote=dict(f1=round(f1(g, vote), 1), accuracy=round(100 * (vote == g).mean(), 1)),
                            vote_gain_f1=[round(float(gain(all_)), 1)] + interval(gain, n, rng, 400))
        x = res[name][t]; print(f"RESULT {name} {t}: {n} clips, accuracy {x['accuracy']}, right in 0..{K} rounds {x['clips_right_in_rounds']} | F1 one list {x['one_list']['f1']}, vote {x['vote']['f1']}, gain {x['vote_gain_f1']} | accuracy vote {x['vote']['accuracy']}")
        for l in LAYERS: print(f"   layer {l}: {probe[l]}")
json.dump(res, open(dest, "w"), indent=1)
