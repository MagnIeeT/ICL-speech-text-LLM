"""Steering: change the state of the last prompt token of a model after one layer. The teacher model is not needed for new clips.

Kinds (--kinds): average = one fixed shift, the same for every clip. random = its control.
map = a small linear map (ridge regression) that turns the state of the model into the state that the teacher would have. mixed = its control, a map learned on
pairs of different clips. The map uses no class labels.

Average shift of a layer = average of (state of the teacher - state of the model) at the last prompt token, same clips and same prompt with symbols.
Shift and map are learned on the MInDS English validation clips (both symbol sets), from the states of save_states.py.
Choose layer and strength on the English test clips, then read French and Korean. The random shift has the length of the average one.

  python experiments/step1_probe/steer.py --name qa_IT_s1 --teacher qa_Sym_s1 --checkpoint X.pt --maps DIR --states DIR --prompt symbols1 --layers 12,15 --out OUT.json
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scoring import read_answer
from save_states import MAPS, join_splits, load_model, SPLITS        # before the other imports: it reads .env
import numpy as np
import torch
from dataload import data_utils
from probe import f1

LEARN = ("symbols1", "symbols2")


def learn_map(X, Y, strength=0.1):
    """Ridge regression from states X to states Y (clips x size). Returns a function for one state. The strength was chosen on English in map_check.py."""
    X, Y = (torch.as_tensor(np.asarray(v), dtype=torch.float64) for v in (X, Y)); mx, my = X.mean(0), Y.mean(0); D = X - mx; K = D @ D.T
    W = torch.linalg.solve(K + strength * K.trace() / len(K) * torch.eye(len(K), dtype=K.dtype), Y - my); M = [v.float() for v in (mx, my, D, W)]

    def apply(x):
        if M[0].device != x.device: M[:] = [v.to(x.device) for v in M]
        mx, my, D, W = M
        return my + (D @ (x - mx)) @ W
    return apply


def learn(folder, name, teacher, layers, maps):
    """({layer: average teacher - model}, {layer: (map, map of mixed pairs)}), English validation clips."""
    load = lambda n: (json.load(open(f"{folder}/{n}.json")), np.load(f"{folder}/{n}.npy", mmap_mode="r"))
    (R, H), (Q, K) = load(name), load(teacher); at = {(r["task"], r["clip"], r["prompt"]): i for i, r in enumerate(Q)}
    use = [(i, at[r["task"], r["clip"], r["prompt"]]) for i, r in enumerate(R) if r["task"] == "minds14_en" and r["split"] == "validation" and r["prompt"] in LEARN]
    out, learned = {}, {}
    for l in layers:
        x, y = (np.stack([np.asarray(V[k, l - 1], "float32") for k in z]) for V, z in zip((H, K), zip(*use))); d = y - x; m = d.mean(0); size = np.linalg.norm(x, axis=1).mean()
        if maps: learned[l] = learn_map(x, y), learn_map(x, y[np.random.default_rng(l).permutation(len(y))])
        print(f"RESULT shift layer {l}: learned on {len(use)} states, length {np.linalg.norm(m):.1f}, a state has {size:.1f}, one clip's own difference {np.linalg.norm(d, axis=1).mean():.1f}", flush=True)
        out[l] = m
    return out, learned


class Steer:
    """Replaces the state x of the last prompt token after layer `layer` by change(x)."""
    def __init__(self, model):
        layers = [m for n, m in model.named_modules() if n.endswith("language_model.model.layers")]
        assert len(layers) == 1, "decoder layers not found"
        self.layer, self.change, self.used = None, None, 0
        for i, m in enumerate(layers[0]): m.register_forward_hook(self.hook(i + 1))

    def hook(self, number):
        def add(_, __, out):
            h = out[0] if isinstance(out, tuple) else out
            if number != self.layer or h.shape[1] == 1: return None              # the prompt pass only
            assert h.shape[0] == 1
            self.used += 1; h = h.clone(); h[0, -1] = self.change(h[0, -1].float()).to(h.dtype)
            return (h, *out[1:]) if isinstance(out, tuple) else h
        return add


def main():
    p = argparse.ArgumentParser()
    for x in ("name", "teacher", "maps", "states", "prompt", "out"): p.add_argument("--" + x, required=True)
    p.add_argument("--checkpoint", default="")
    p.add_argument("--layers", default="12,15,18,20")
    p.add_argument("--strengths", default="1,2")
    p.add_argument("--kinds", default="average,random")
    p.add_argument("--limit", type=int, default=0, help="test run: clips per task")
    a = p.parse_args(); layers = [int(x) for x in a.layers.split(",")]; strengths = [float(x) for x in a.strengths.split(",")]; kinds = a.kinds.split(",")

    shift, maps = learn(a.states, a.name, a.teacher, layers, "map" in kinds)
    names = json.load(open(f"{a.maps}/{MAPS[a.prompt]}.json")); learned = {s for q in LEARN for s in json.load(open(f"{a.maps}/{MAPS[q]}.json"))["minds14_en"].values()}
    print("RESULT symbols in the French or Korean list that were also used to learn the shift:", sorted(learned & {s for t in ("minds14_fr", "minds14_ko") for s in names[t].values()}), flush=True)
    clips = []
    for task in SPLITS:
        d, info = join_splits(task, 0)
        if task == "minds14_en":                                                 # validation clips taught the shift
            idx = [i for i, x in enumerate(info) if x["split"] == "test"]; d, info = d.select(idx), [info[i] for i in idx]
        if a.limit:                                                              # test run: spread over the classes, the clips are sorted by class
            idx = np.linspace(0, len(info) - 1, a.limit).astype(int).tolist(); d, info = d.select(idx), [info[i] for i in idx]
        data_utils._DATASET_CACHE[f"{task}_test"] = d; clips += [dict(task=task, **x) for x in info]
    saved = {(r["task"], r["clip"]): read_answer(r["raw"], r["task"], a.prompt)[0] for r in json.load(open(f"{a.states}/{a.name}.json")) if r["prompt"] == a.prompt}
    run = load_model(a.name, a.checkpoint, [a.prompt], a.maps); steer = Steer(run.model)

    def add(v):
        v = torch.tensor(v, dtype=torch.float32)
        return lambda x: x + v.to(x.device)

    def ask(layer=None, change=None):
        steer.layer, steer.change, steer.used = layer, change, 0
        _, _, P = run.run_comprehensive_inference()
        assert len(P) == len(clips) and all(x["dataset_type"] == c["task"] and x["true_label"].lower() == c["gold"] for x, c in zip(P, clips))
        assert steer.used == (0 if layer is None else len(clips)), "the shift was not added exactly once per clip"
        return [x["raw_prediction"] for x in P]

    rows, before = [], None
    def report(raw, layer, strength, kind):
        nonlocal before
        y = [read_answer(r, c["task"], a.prompt)[0] for r, c in zip(raw, clips)]; before = before or y
        rows.extend(dict(c, layer=layer, strength=strength, shift=kind, raw=r, answer=v) for c, r, v in zip(clips, raw, y))
        for t in SPLITS:
            X = [(c["gold"], b, v) for c, b, v in zip(clips, before, y) if c["task"] == t]; g, b, v = (np.array(z) for z in zip(*X)); wrong = b != g
            print(f"RESULT {kind:7} layer {layer} strength {strength} {t} n={len(g)}  F1 {f1(g, v):.1f}  accuracy {100 * (v == g).mean():.1f}  fixed {int((v == g)[wrong].sum())} of {wrong.sum()}"
                  f"  broken {int((v != g)[~wrong].sum())} of {(~wrong).sum()}  not listed {100 * (v == 'not listed').mean():.0f}%", flush=True)
        return y

    y = report(ask(), None, 0, "none")
    same = np.mean([saved[c["task"], c["clip"]] == v for c, v in zip(clips, y)]); print(f"RESULT check: {100 * same:.1f}% same answers as saved without a shift", flush=True)
    assert same >= 0.95
    y0 = ask(layers[0], add(0 * shift[layers[0]])); assert np.mean([u == r["raw"] for u, r in zip(y0, rows)]) >= 0.99, "a shift of zero changes the answers"
    far = ask(layers[-1], add(10 * shift[layers[-1]])); moved = np.mean([u != r["raw"] for u, r in zip(far, rows)])
    print(f"RESULT check: a shift 10 times too long changes {100 * moved:.0f}% of the answers", flush=True); assert moved > 0.2, "the shift does not reach the answer"
    for l in layers:
        noise = np.random.default_rng(l).normal(size=len(shift[l])); noise *= np.linalg.norm(shift[l]) / np.linalg.norm(noise)
        for kind in kinds:
            if kind in ("map", "mixed"): report(ask(l, maps[l][kind == "mixed"]), l, 1.0, kind); continue
            for s in strengths: report(ask(l, add(s * {"average": shift[l], "random": noise}[kind])), l, s, kind)
    os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(rows, open(a.out, "w"))


if __name__ == "__main__":
    main()
