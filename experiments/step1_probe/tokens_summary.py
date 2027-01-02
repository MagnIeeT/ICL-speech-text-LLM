"""Two summaries on saved answers, CPU only. Writes one JSON for the tables.

1. copy: results of copy_tokens.py. % of the wrong clips that become right (fixed) and % of the right clips that become wrong (broken), per layer,
   and how often a copied clip of another class moves the answer to its class, per class.
2. symbols: for each class, how often the answer is right with symbol set 1 and 2, on clips that are right with regular names, next to the probe.

  python experiments/step1_probe/tokens_summary.py FOLDER STATES_JSON_FOLDER OUT.json
  FOLDER: tokens_*.json and step1_probe_answers.json. STATES_JSON_FOLDER: qa_IT_s1.json, qa_Sym_s1.json of save_states.py
"""
import json, sys
from collections import defaultdict
from scoring import answer_class, _maps

TASKS = ("minds14_fr", "minds14_ko")
folder, saved, dest = sys.argv[1:]; out = {"copy": {}, "symbols": {}}
percent = lambda hits: round(100 * sum(hits) / len(hits), 3)

for name, file in (("IT", "tokens_qa_IT_s1_names_to_symbols1"), ("Sym", "tokens_qa_Sym_s1_symbols1_to_names")):
    rows = json.load(open(f"{folder}/{file}.json"))
    for t in TASKS:
        res = out["copy"][f"{name}|{t}"] = {}
        for layer in sorted({r["layer"] for r in rows if r["donor"] != "self"}):
            for tokens in ("all", "closing"):
                X = [r for r in rows if (r["task"], r["layer"], r["tokens"], r["donor"]) == (t, layer, tokens, "same")]
                fix, keep = ([r["answer"] == r["gold"] for r in X if r["group"] == g] for g in ("fix", "keep"))
                moved = defaultdict(list)
                for r in rows:
                    if (r["task"], r["layer"], r["tokens"], r["donor"]) == (t, layer, tokens, "other"): moved[r["donor_gold"]].append(r["answer"] == r["donor_gold"])
                res[f"{layer}|{tokens}"] = dict(wrong_clips=len(fix), fixed=percent(fix), right_clips=len(keep), broken=round(100 - percent(keep), 3),
                                                moved={c: [sum(v), len(v)] for c, v in sorted(moved.items())})

probe = json.load(open(f"{folder}/step1_probe_answers.json"))
for name in ("qa_IT_s1", "qa_Sym_s1"):
    R = json.load(open(f"{saved}/{name}.json")); said = {(r["task"], r["clip"], r["prompt"]): answer_class(r["raw"], r["task"], r["prompt"]) for r in R}
    gold = {(r["task"], r["clip"]): r["gold"] for r in R}
    for t in TASKS:
        known = [k for k in gold if k[0] == t and said[k + ("names",)] == gold[k]]; ok = lambda k, p: said[k + (p,)] == gold[k]
        wrong = [k for k in known if not ok(k, "symbols1")]
        out["symbols"][f"{name}|{t}"] = dict(
            wrong_set1=len(wrong), of_these_right_set2=sum(ok(k, "symbols2") for k in wrong), of_these_same_wrong_class_set2=sum(said[k + ("symbols2",)] == said[k + ("symbols1",)] for k in wrong),
            classes={c: dict(clips=len(X), set1=percent([ok(k, "symbols1") for k in X]), set2=percent([ok(k, "symbols2") for k in X]), probe=percent([probe[name + "|symbols"][t][k[1]] == c for k in X]),
                             symbol1={a.lower(): b for a, b in _maps["symbols1"][t].items()}[c], symbol2={a.lower(): b for a, b in _maps["symbols2"][t].items()}[c])
                     for c in sorted(set(gold.values())) for X in [[k for k in known if gold[k] == c]] if X})
json.dump(out, open(dest, "w"), indent=1)
