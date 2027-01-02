"""Part B in numbers: reads the files of patch.py and the probe's answers, writes one JSON for the table.

For every setting, task and group of clips, per layer and donor, in %: right = the answer is the right class, donor = the class of the donor clip.
probe = the probe on the unchanged states of the same clips.

  python experiments/step1_probe/patch_summary.py FOLDER OUT.json      FOLDER holds patch_*.json and step1_probe_answers.json
"""
import json, sys
from scoring import answer_class

KIND = {"names": "names", "symbols1": "symbols", "symbols2": "symbols", "labels1": "labels"}
#        file                                          studied model, weak prompt
FILES = {"qa_IT_s1_symbols1": ("qa_IT_s1", "symbols1"), "qa_IT_s1_symbols2": ("qa_IT_s1", "symbols2"), "qa_IT_s1_labels1": ("qa_IT_s1", "labels1"),
         "qa_Sym_s1_symbols1_to_qa_Sym_s1_names": ("qa_Sym_s1", "names"), "qa_Sym_s1_labels1_to_qa_Sym_s1_names": ("qa_Sym_s1", "names"),
         "qa_IT_s1_names_to_qa_base_names": ("qa_base", "names"), "qa_Sym_s1_symbols1_to_qa_base_symbols1": ("qa_base", "symbols1"),
         "qa_Sym_s1_symbols1_to_qa_IT_s1_symbols1": ("qa_IT_s1", "symbols1")}

folder, dest = sys.argv[1:]; probe = json.load(open(f"{folder}/step1_probe_answers.json")); out = {}
percent = lambda hits: round(100 * sum(hits) / len(hits), 3)
for file, (model, prompt) in FILES.items():
    rows = json.load(open(f"{folder}/patch_{file}.json")); out[file] = {}
    for r in rows: r["answer"] = answer_class(r["raw"], r["task"], prompt)
    for task in ("minds14_fr", "minds14_ko"):
        for group in ("fix", "keep"):
            X = [r for r in rows if r["task"] == task and r["group"] == group]; gold = {r["clip"]: r["gold"] for r in X}
            said = probe[f"{model}|{KIND[prompt]}"][task]; res = dict(clips=len(gold), probe=percent([said[c] == g for c, g in gold.items()]))
            for donor in ("same", "other"):
                for layer in sorted({r["layer"] for r in X if r["donor"] == donor}):
                    Y = [r for r in X if r["donor"] == donor and r["layer"] == layer]; assert len(Y) == len(gold)
                    res.setdefault(donor, {})[layer] = dict(right=percent([r["answer"] == r["gold"] for r in Y]), donor=percent([r["answer"] == r["donor_gold"] for r in Y]))
            out[file][f"{task}|{group}"] = res
json.dump(out, open(dest, "w"), indent=1)
