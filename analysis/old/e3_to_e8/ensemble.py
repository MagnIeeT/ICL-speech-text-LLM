"""Naming ensemble: average each class's probability under real names and under label1..N.

Uses label_scores saved by SCORE_LABELS=1 runs (metrics/2026-12-21/cal_*). For each naming, the audio
scores are normalised over the shown classes (softmax of log p(name + EOS | audio, legend)); the ensemble
picks the class with the highest mean log-probability over the two namings. No extra inference.
Usage: python3 analysis/old/e3_to_e8/ensemble.py RUN_DIR [RUN_DIR ...]
"""
import argparse, math, os, sys
from statistics import mean
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calibration import TASKS, load, macro_f1


def logsoftmax(d):
    m = max(d.values())
    z = m + math.log(sum(math.exp(v - m) for v in d.values()))
    return {k: v - z for k, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args()
    print(f"{'run':14} {'task':13} {'real':>6} {'label1':>6} {'ens':>6}  {'ens-best':>8}")
    for run in args.runs:
        data = load(run)
        avg = {k: [] for k in ("real", "label1", "ens")}
        for t in TASKS:
            R, G = data["real"].get(t), data["label1"].get(t)
            if not R or not G:
                continue
            assert len(R) == len(G) and all(a["gold"] == b["gold"] for a, b in zip(R, G)), (run, t)
            golds = [x["gold"] for x in R]
            pr, pg, pe = [], [], []
            for a, b in zip(R, G):
                la = logsoftmax({c: v[0] for c, v in a["s"].items()})
                lb = logsoftmax({c: v[0] for c, v in b["s"].items()})
                assert la.keys() == lb.keys()
                pr.append(max(la, key=la.get)); pg.append(max(lb, key=lb.get))
                pe.append(max(la, key=lambda c: la[c] + lb[c]))
            f = {"real": macro_f1(golds, pr, sorted(la)), "label1": macro_f1(golds, pg, sorted(la)),
                 "ens": macro_f1(golds, pe, sorted(la))}
            for k in avg:
                avg[k].append(f[k])
            print(f"{os.path.basename(run.rstrip('/')):14} {t:13} {f['real']:6.3f} {f['label1']:6.3f} {f['ens']:6.3f}  "
                  f"{f['ens'] - max(f['real'], f['label1']):+8.3f}")
        a = {k: mean(v) for k, v in avg.items()}
        print(f"{os.path.basename(run.rstrip('/')):14} {'AVG':13} {a['real']:6.3f} {a['label1']:6.3f} {a['ens']:6.3f}  "
              f"{a['ens'] - max(a['real'], a['label1']):+8.3f}\n")


if __name__ == "__main__":
    main()
