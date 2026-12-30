"""Item-level name measures on MELD (test, 2610 clips, 7 emotions).

Same definitions as name_bias.py, applied to the MELD runs of 2026-12-21:
  agreement : share of items with the same answer under real names and label1
              (both answers on-list)
  pull      : per emotion, (picks with real names - picks with label1) / gold count,
              on items whose label1 answer is on-list
  hurt/help : right with label1 and wrong with real names, and the reverse
  inherited : wrong real-name answers equal to the pre-trained model's answer,
              vs a within-class shuffle of the pre-trained answers

Usage:  python analysis/old/e3_to_e8/meld_items.py
"""
import json, os, random
from collections import Counter, defaultdict

M = os.path.expanduser("~/training/symbol_training/metrics/2026-12-21")
C = ["neutral", "joy", "sadness", "anger", "fear", "disgust", "surprise"]
RUNS = {"qwen": ["base", "IT", "DefCheck", "Sym", "Mixed"], "af3": ["base", "IT", "Sym"]}
PFX = {"qwen": "qa", "af3": "af"}


def load(backbone, name):
    r = f"meld_{PFX[backbone]}_{name}"
    out = defaultdict(list)
    for x in json.load(open(f"{M}/{r}/{r}_p.json")):
        out[x["validation_mode"]].append({"text": x["text"], "gold": x["true_label"].strip().lower(),
                                          "pred": str(x["predicted_label"]).strip().lower()})
    return out["original"], out["fixed_generic_shuf1"]


def main():
    rng = random.Random(0)
    for bb, names in RUNS.items():
        data = {n: load(bb, n) for n in names}
        base = data["base"][0]
        byc = defaultdict(list)
        for x in base:
            byc[x["gold"]].append(x["pred"])
        print(f"\n######## {bb} ########")
        for n, (real, gen) in data.items():
            assert all(a["text"] == b["text"] for a, b in zip(real, gen)) and len(real) == len(gen)
            both = [(a, b) for a, b in zip(real, gen) if a["pred"] in C and b["pred"] in C]
            agree = sum(a["pred"] == b["pred"] for a, b in both) / max(1, len(both))
            keep = [(a, b) for a, b in zip(real, gen) if b["pred"] in C]
            hurt = sum(b["pred"] == b["gold"] and a["pred"] != a["gold"] for a, b in keep)
            helped = sum(b["pred"] != b["gold"] and a["pred"] == a["gold"] for a, b in keep)
            gold = Counter(a["gold"] for a, _ in keep)
            cr, cg = Counter(a["pred"] for a, _ in keep), Counter(b["pred"] for _, b in keep)
            pull = {c: (cr[c] - cg[c]) / gold[c] for c in C if gold[c]}
            line = (f"{n:9} on-list both={len(both):4d}  agree={agree:4.0%}  "
                    f"hurt={hurt:3d} helped={helped:3d}  pull: "
                    + " ".join(f"{c[:4]} {p:+.2f}" for c, p in pull.items()))
            if n != "base":
                wrong = [(a["gold"], a["pred"], b["pred"]) for a, b in zip(real, base) if a["pred"] != a["gold"]]
                same = sum(p == bp for _, p, bp in wrong) / len(wrong)
                ch = sum(sum(rng.choice(byc[g]) == p for g, p, _ in wrong) for _ in range(200)) / 200 / len(wrong)
                line += f"  | inherited {same:4.0%} vs chance {ch:4.0%} (n={len(wrong)})"
            print(line)


if __name__ == "__main__":
    main()
