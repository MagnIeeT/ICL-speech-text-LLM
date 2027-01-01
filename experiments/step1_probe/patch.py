"""Part B: does the model use the class that the probe reads? Copy a hidden state into the weak prompt and see if the answer changes.

For a clip and a layer, the state at the last prompt token is replaced by the one saved for the strong prompt (save_states.py), then the
model answers as usual. Strong and weak: --source and --prompt, regular names and symbols for IT, the other way round for Sym. Donor of the state:
  same   the same clip. If that state carries the choice of class, the answer becomes right.
  other  a clip of another class that the model gets right with the strong prompt. The answer should then move to the class of that clip.
  self   check: the state of this clip with this same prompt, which must not change the answer.
Clips, French and Korean: "fix" = right with the strong prompt, wrong with the weak one; "keep" = right with both, a sample.

With --source-name the state comes from another model, for example from Sym into the pre-trained model with the same prompt.

  python experiments/step1_probe/patch.py --name qa_IT_s1 --checkpoint X.pt --maps DIR --states DIR --prompt symbols1 --out OUT.json
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scoring import answer_class, read_answer
from save_states import MAPS, join_splits, load_model, SPLITS        # before the other imports: it reads .env
import numpy as np
import torch
from collections import Counter
from dataload import data_utils
from utils.evaluation_utils import _canonical

TEST = ("minds14_fr", "minds14_ko")


def saved(folder, name, prompt):
    """{(task, clip): (row, state of every layer)} of a saved run for one prompt."""
    for n in (name, name + "_labels"):
        if os.path.exists(f"{folder}/{n}.json"):
            R = json.load(open(f"{folder}/{n}.json")); H = np.load(f"{folder}/{n}.npy", mmap_mode="r")
            for r in R: r["answer"] = answer_class(r["raw"], r["task"], r["prompt"])      # scored as in the first paper
            out = {(r["task"], r["clip"]): (r, H, i) for i, r in enumerate(R) if r["prompt"] == prompt}
            if out: return out
    raise SystemExit(f"no saved states for {name}, {prompt}")


class Patch:
    """Replaces the last prompt token after one layer. `queue` holds one state per clip, in the order of the clips."""
    def __init__(self, model):
        layers = [m for n, m in model.named_modules() if n.endswith("language_model.model.layers")]
        assert len(layers) == 1, "decoder layers not found"
        self.layer, self.queue, self.now, generate = None, [], None, model.generate_output
        for i, m in enumerate(layers[0]): m.register_forward_hook(self.hook(i + 1))

        def generate_patched(batch, **kw):
            self.now = self.queue.pop(0) if self.layer else None
            return generate(batch, **kw)
        model.generate_output = generate_patched

    def hook(self, number):
        def put(_, __, out):
            h = out[0] if isinstance(out, tuple) else out
            if self.now is None or number != self.layer or h.shape[1] == 1: return None       # the prompt pass only
            h = h.clone(); h[0, -1] = torch.as_tensor(self.now, dtype=h.dtype, device=h.device)
            return (h, *out[1:]) if isinstance(out, tuple) else h
        return put


def main():
    p = argparse.ArgumentParser()
    for x in ("name", "maps", "states", "prompt", "out"): p.add_argument("--" + x, required=True)
    p.add_argument("--checkpoint", default="")
    p.add_argument("--source", default="names", help="strong prompt, the state comes from here")
    p.add_argument("--source-name", default="", help="take the state from another model (same base model), default: the model itself")
    p.add_argument("--layers", default="8,12,15,18,20,22,25,29")
    p.add_argument("--keep", type=int, default=80, help="clips per task that are right with both prompts")
    p.add_argument("--limit", type=int, default=0, help="test run: clips per task and group")
    a = p.parse_args(); layers = [int(x) for x in a.layers.split(",")]; rng = np.random.default_rng(0)
    strong, target = saved(a.states, a.source_name or a.name, a.source), saved(a.states, a.name, a.prompt)
    right = lambda d, k: d[k][0]["answer"] == d[k][0]["gold"]

    # choose the clips and a donor of another class for each
    clips = []
    for task in SPLITS:
        d, info = join_splits(task, 0)
        good = [x["clip"] for x in info if task in TEST and right(strong, (task, x["clip"]))]
        fix = [c for c in good if not right(target, (task, c))]; keep = [c for c in good if right(target, (task, c))]
        keep = list(rng.permutation(keep)[:a.keep])
        if a.limit: fix, keep = fix[:a.limit], keep[:a.limit]
        group = {**{c: "fix" for c in fix}, **{c: "keep" for c in keep}}
        idx = [i for i, x in enumerate(info) if x["clip"] in group]
        data_utils._DATASET_CACHE[f"{task}_test"] = d.select(idx or [0])          # English: one clip that is not used, the loader wants every task
        for i in idx or [0]:
            x = info[i]; c = dict(task=task, clip=x["clip"], gold=x["gold"], group=group.get(x["clip"]))
            if idx:
                before = target[task, x["clip"]][0]
                gold = {k: strong[task, k][0]["gold"] for k in good}
                c.update(before=before["answer"], donor=str(rng.choice([k for k in good if gold[k] not in (x["gold"], before["answer"])])))
                c["donor_gold"] = gold[c["donor"]]
            clips.append(c)

    run = load_model(a.name, a.checkpoint, [a.prompt], a.maps); patch = Patch(run.model)
    def names_in(prompt):
        """{task: {class: name in this prompt}}"""
        if prompt == "names": return {t: {x: x for x in {v[0]["gold"] for (u, _), v in strong.items() if u == t}} for t in TEST}
        return json.load(open(f"{a.maps}/{MAPS[prompt]}.json"))
    strong_names = names_in(a.source)
    state = lambda d, k, l: np.array(d[k][1][d[k][2], l - 1])
    size = next(iter(strong.values()))[1].shape[2]

    def answers(layer, donor):
        source = {"self": target}.get(donor, strong)
        patch.layer = layer
        patch.queue = [] if layer is None else [state(source, (c["task"], c["donor"] if donor == "other" else c["clip"]), layer) if c["group"] else np.zeros(size) for c in clips]
        _, _, P = run.run_comprehensive_inference()
        assert len(P) == len(clips) and not patch.queue and all(x["dataset_type"] == c["task"] and x["true_label"].lower() == c["gold"] for x, c in zip(P, clips))
        out = []
        for x, c in zip(P, clips):
            if not c["group"]: continue
            y, as_shown = read_answer(x["raw_prediction"], c["task"], a.prompt); said = _canonical(x["raw_prediction"])
            kind = ("name of the strong prompt" if not as_shown and (y != "not listed" or said in {_canonical(n) for n in strong_names[c["task"]].values()})
                    else "right" if y == c["gold"] else "donor class" if donor == "other" and y == c["donor_gold"]
                    else "unchanged" if y == c["before"] else "other listed" if y != "not listed" else "not listed")
            out.append(dict(task=c["task"], clip=c["clip"], group=c["group"], gold=c["gold"], before=c["before"], layer=layer, donor=donor, donor_gold=c["donor_gold"], raw=x["raw_prediction"], answer=y, kind=kind))
        return out

    rows = []
    checks = [(None, "none"), (layers[len(layers) // 2], "self")]
    for layer, donor in checks + [(l, d) for l in layers for d in ("same", "other")]:
        new = answers(layer, donor); rows += new
        for t in TEST:
            for g in ("fix", "keep"):
                k = Counter(r["kind"] for r in new if r["task"] == t and r["group"] == g); n = sum(k.values())
                if n: print(f"RESULT layer {layer} {donor:5} {t} {g:4} n={n:3}  " + "  ".join(f"{x} {100 * v / n:.0f}%" for x, v in k.most_common()), flush=True)
        if (layer, donor) in checks:                                              # nothing was changed, so nothing may change
            same = np.mean([r["answer"] == r["before"] for r in new]); print(f"RESULT check {donor}: {100 * same:.1f}% same answers as saved")
            assert same >= 0.95, "the unpatched answers do not match the saved ones"
    os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(rows, open(a.out, "w"))


if __name__ == "__main__":
    main()
