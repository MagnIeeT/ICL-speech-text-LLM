"""Per-item name-bias analysis on the 4 unseen test tasks.

For each model we compare predictions on the SAME items under real label names
and under generic names (label1..N, generic_shuf1.json, mapped back to classes).

  A. name pull: per label, (#picks with real names - #picks with label1) / #gold.
     Positive = the real name attracts answers, negative = the name repels them.
  B. inherited errors: on items a model gets wrong with real names, how often its
     answer equals the base model's answer (vs a within-class shuffle of base).
  C. name-induced vs name-rescued items: right with label1 and wrong with real
     names, and the reverse.

Usage:  python analysis/old/e3_to_e8/name_bias.py [--csv out.csv]
"""
import argparse, csv, glob, json, os, random
from collections import Counter, defaultdict

M = os.path.expanduser("~/training/symbol_training/metrics")
TASKS = ["ravdess_song", "skit_s2i", "minds14_fr", "minds14_ko"]
GEN = "fixed_generic_shuf1"

# (model) -> {"real": (run dir, mode), "label1": (run dir, mode)}; base needs real only.
SOURCES = {
    "qwen": {
        "base": {"real": ("2026-09-01/234052_*", "original")},
        "IT": {"real": ("2026-09-01/235158_*", "original"), "label1": ("2026-11-25/gl_IT_s1_g1", "fixed")},
        "DefCheck": {"real": ("2026-11-23/dgtrap_A2_ep4_test", "original"), "label1": ("2026-11-25/gl_A2_s1_g1", "fixed")},
        "Sym": {"real": ("2026-09-02/092928_*", "original"), "label1": ("2026-11-25/gl_Sym_s1_g1", "fixed")},
        "Mixed": {"real": ("2026-11-28/nt_A0sym", "original"), "label1": ("2026-11-28/nt_A0sym", GEN)},
        "Wei": {"real": ("2026-09-02/093905_*", "original")},
        "Flip": {"real": ("2026-09-03/181456_*", "original")},
    },
    "af3": {
        "base": {"real": ("2026-12-20/af_nt_base", "original"), "label1": ("2026-12-20/af_nt_base", GEN)},
        **{f"IT_s{s}": {"real": (f"2026-12-20/af_nt_IT_s{s}", "original"), "label1": (f"2026-12-20/af_nt_IT_s{s}", GEN)} for s in (1, 2, 3)},
        **{f"Sym_s{s}": {"real": (f"2026-12-20/af_nt_Sym_s{s}", "original"), "label1": (f"2026-12-20/af_nt_Sym_s{s}", GEN)} for s in (1, 2, 3)},
    },
}

_cache = {}


def load(pattern, mode):
    files = glob.glob(f"{M}/{pattern}/*_p.json")
    if len(files) != 1:
        return None
    if files[0] not in _cache:
        _cache[files[0]] = json.load(open(files[0]))
    out = defaultdict(list)
    for x in _cache[files[0]]:
        if x["dataset_type"] in TASKS and x["validation_mode"] == mode:
            out[x["dataset_type"]].append({
                "text": x["text"],
                "gold": str(x["true_label"]).strip().lower(),
                "pred": str(x["predicted_label"]).strip().lower(),
            })
    return out


def aligned(a, b):
    return len(a) == len(b) and all(x["text"] == y["text"] and x["gold"] == y["gold"] for x, y in zip(a, b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()
    rng = random.Random(0)
    rows = []

    for backbone, models in SOURCES.items():
        data = {}
        for name, src in models.items():
            d = {k: load(*v) for k, v in src.items()}
            if all(v is not None for v in d.values()):
                data[name] = d
            else:
                print(f"[{backbone}] skip {name}: predictions not found")
        if "base" not in data:
            continue
        base = data["base"]["real"]
        print(f"\n######## {backbone} ########")

        # A. name pull per label
        print("\nA. Name pull per label = (picks with real names - picks with label1) / gold count")
        for name, d in data.items():
            if "label1" not in d:
                continue
            for t in TASKS:
                assert aligned(d["real"][t], d["label1"][t]), (backbone, name, t)
                labs = {x["gold"] for x in d["real"][t]}
                # keep items whose label1 answer is on-list, so pull measures names, not format failures
                keep = [(r, g) for r, g in zip(d["real"][t], d["label1"][t]) if g["pred"] in labs]
                if len(keep) < 0.5 * len(d["real"][t]):
                    print(f"  {name:9} {t:13} skipped: only {len(keep)}/{len(d['real'][t])} label1 answers on-list")
                    continue
                real, gen = [r for r, _ in keep], [g for _, g in keep]
                gold = Counter(x["gold"] for x in real)
                cr, cg = Counter(x["pred"] for x in real), Counter(x["pred"] for x in gen)
                pulls = {l: (cr[l] - cg[l]) / gold[l] for l in gold}
                for l, p in pulls.items():
                    rows.append({"backbone": backbone, "model": name, "task": t, "analysis": "pull",
                                 "label": l, "value": round(p, 3), "real": cr[l], "label1": cg[l], "gold": gold[l]})
                top = sorted(pulls.items(), key=lambda kv: kv[1])
                rep = [f"{l} {p:+.2f}" for l, p in top[:2] + top[-2:] if abs(p) >= 0.25]
                print(f"  {name:9} {t:13} {'; '.join(rep) if rep else '(no label moves by >= 0.25)'}")

        # B. inherited errors
        print("\nB. Wrong answers (real names) that equal base's answer, vs within-class shuffle of base")
        for name, d in data.items():
            if name == "base":
                continue
            tw = tm = tc = 0
            for t in TASKS:
                assert aligned(base[t], d["real"][t]), (backbone, name, t)
                byc = defaultdict(list)
                for x in base[t]:
                    byc[x["gold"]].append(x["pred"])
                wrong = [(x["gold"], x["pred"], b["pred"]) for x, b in zip(d["real"][t], base[t]) if x["pred"] != x["gold"]]
                m = sum(p == bp for _, p, bp in wrong)
                c = sum(sum(rng.choice(byc[g]) == p for g, p, _ in wrong) for _ in range(200)) / 200
                tw, tm, tc = tw + len(wrong), tm + m, tc + c
                rows.append({"backbone": backbone, "model": name, "task": t, "analysis": "inherited",
                             "label": "", "value": round(m / max(1, len(wrong)), 3), "real": len(wrong),
                             "label1": round(c / max(1, len(wrong)), 3), "gold": ""})
            print(f"  {name:9} wrong={tw:4d}  same-as-base={tm / tw:5.0%}  chance={tc / tw:5.0%}")

        # C. name-induced vs name-rescued
        print("\nC. Items right with label1 but wrong with real names (hurt) and the reverse (helped); off-list label1 answers skipped")
        for name, d in data.items():
            if "label1" not in d:
                continue
            parts = []
            for t in TASKS:
                # skip items whose label1 answer is off-list: a format failure, not a name effect
                labs = {x["gold"] for x in d["real"][t]}
                pairs = [(r, g) for r, g in zip(d["real"][t], d["label1"][t]) if g["pred"] in labs]
                hurt = sum(g["pred"] == g["gold"] and r["pred"] != r["gold"] for r, g in pairs)
                help_ = sum(g["pred"] != g["gold"] and r["pred"] == r["gold"] for r, g in pairs)
                rows.append({"backbone": backbone, "model": name, "task": t, "analysis": "hurt_helped",
                             "label": "", "value": help_ - hurt, "real": hurt, "label1": help_, "gold": len(d["real"][t])})
                parts.append(f"{t.split('_')[0]}{'_' + t.split('_')[1] if 'minds' in t else ''} -{hurt}/+{help_}")
            print(f"  {name:9} " + "  ".join(parts))

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
