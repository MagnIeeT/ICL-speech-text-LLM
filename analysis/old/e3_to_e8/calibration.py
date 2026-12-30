"""Silent-audio calibration, offline, from predictions saved with SCORE_LABELS=1.

Each item carries label_scores = {class: [log p(name | audio), log p(name | silence)]},
the second scored on silent audio of the same length with the same legend.

For every run, naming (real names / label1..N) and task we report macro F1 of
  gen    the model's generated answer (off-list = wrong)
  score  argmax_y log p(y | audio)                 (always on-list)
  cal    argmax_y log p(y | audio) - log p(y | silence)
plus the silent prior (which class silence favours), and, across namings, how
much calibration narrows the real-vs-label1 gap and raises their agreement.

Usage: python analysis/old/e3_to_e8/calibration.py RUN_DIR [RUN_DIR ...] [--csv out.csv]
       RUN_DIR = metrics/<date>/<run>
"""
import argparse, csv, glob, json, math, os
from collections import Counter, defaultdict

TASKS = ["ravdess_song", "skit_s2i", "minds14_fr", "minds14_ko"]
NAMING = {"original": "real", "fixed": "label1"}


def macro_f1(golds, preds, classes):
    f = []
    for c in classes:
        tp = sum(g == c and p == c for g, p in zip(golds, preds))
        fp = sum(g != c and p == c for g, p in zip(golds, preds))
        fn = sum(g == c and p != c for g, p in zip(golds, preds))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(f) / len(f)


def softmax(d):
    m = max(d.values())
    e = {k: math.exp(v - m) for k, v in d.items()}
    z = sum(e.values())
    return {k: v / z for k, v in e.items()}


def load(run_dir):
    f = glob.glob(os.path.join(run_dir, "*_p.json"))
    assert len(f) == 1, (run_dir, f)
    out = defaultdict(lambda: defaultdict(list))
    for x in json.load(open(f[0])):
        if x["dataset_type"] in TASKS and x["validation_mode"] in NAMING and x.get("label_scores"):
            s = {k.lower(): v for k, v in x["label_scores"].items()}
            if any(v[1] is None for v in s.values()):
                continue
            out[NAMING[x["validation_mode"]]][x["dataset_type"]].append({
                "gold": str(x["true_label"]).strip().lower(),
                "gen": str(x["predicted_label"]).strip().lower(),
                "s": s,
            })
    return out


def analyse(run_dir, rows):
    name = os.path.basename(run_dir.rstrip("/"))
    data = load(run_dir)
    print(f"\n==== {name}")
    preds = {}
    for naming in ("real", "label1"):
        if naming not in data:
            continue
        avg = defaultdict(list)
        for t in TASKS:
            items = data[naming].get(t, [])
            if not items:
                continue
            classes = sorted(items[0]["s"])
            golds = [x["gold"] for x in items]
            p_gen = [x["gen"] for x in items]
            p_sc = [max(x["s"], key=lambda c: x["s"][c][0]) for x in items]
            p_cal = [max(x["s"], key=lambda c: x["s"][c][0] - x["s"][c][1]) for x in items]
            prior = defaultdict(float)
            for x in items:
                for c, p in softmax({c: v[1] for c, v in x["s"].items()}).items():
                    prior[c] += p / len(items)
            top = max(prior, key=prior.get)
            r = {"run": name, "naming": naming, "task": t, "n": len(items),
                 "gen": macro_f1(golds, p_gen, classes), "score": macro_f1(golds, p_sc, classes),
                 "cal": macro_f1(golds, p_cal, classes), "prior_top": top, "prior_top_p": prior[top],
                 "pred_top_score": Counter(p_sc).most_common(1)[0][0],
                 "pred_top_cal": Counter(p_cal).most_common(1)[0][0]}
            rows.append(r)
            for k in ("gen", "score", "cal"):
                avg[k].append(r[k])
            preds[(naming, t)] = (p_sc, p_cal)
            print(f"  {naming:6} {t:13} n={len(items):4d}  gen {r['gen']:.3f}  score {r['score']:.3f}  "
                  f"cal {r['cal']:.3f}  | silence favours {top} ({prior[top]:.2f})  "
                  f"most picked: {r['pred_top_score']} -> {r['pred_top_cal']}")
        print(f"  {naming:6} {'AVG':13}         gen {sum(avg['gen'])/len(avg['gen']):.3f}  "
              f"score {sum(avg['score'])/len(avg['score']):.3f}  cal {sum(avg['cal'])/len(avg['cal']):.3f}")
    # agreement between namings, before and after calibration
    if "real" in data and "label1" in data:
        for t in TASKS:
            if ("real", t) in preds and ("label1", t) in preds:
                (rs, rc), (gs, gc) = preds[("real", t)], preds[("label1", t)]
                a0 = sum(a == b for a, b in zip(rs, gs)) / len(rs)
                a1 = sum(a == b for a, b in zip(rc, gc)) / len(rc)
                rows.append({"run": name, "naming": "agree", "task": t, "n": len(rs), "score": a0, "cal": a1})
                print(f"  agree  {t:13} real vs label1: {a0:.0%} -> {a1:.0%} after calibration")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    rows = []
    for r in a.runs:
        analyse(r, rows)
    if a.csv:
        keys = sorted({k for r in rows for k in r})
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {a.csv}")


if __name__ == "__main__":
    main()
