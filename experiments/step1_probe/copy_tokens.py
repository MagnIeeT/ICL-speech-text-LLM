"""Part B with more tokens: copy the states of all tokens after the class list, not only of the last one.

The prompt is: class list, audio, closing tokens. Audio and closing tokens are the same with regular names and with symbols, so they line up.
The model first answers the strong prompt and we keep these states. Then it answers the weak prompt while they are copied in at one layer.
The class list itself is never touched. One layer is enough: copying at layers 16 to 20 gives the same states after 20 as copying at 20.
  tokens  all = audio and closing tokens, closing = only the tokens after the audio
  donor   same = the same clip, other = a clip of another class with at least as many audio tokens (control), self = check, nothing may change
Clips: those of an earlier run of patch.py (--clips), so that both can be compared.

  python experiments/step1_probe/copy_tokens.py --name qa_IT_s1 --checkpoint X.pt --maps DIR --source names --prompt symbols1 --clips PATCH.json --out OUT.json
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scoring import read_answer
from save_states import join_splits, load_model, SPLITS        # before the other imports: it reads .env
import numpy as np
import torch
from collections import Counter
from dataload import data_utils

TEST = ("minds14_fr", "minds14_ko")


class Tokens:
    """Keeps or replaces the states from the first audio token on. Set `keep` (a list) or `queue` (one entry per clip) before a pass."""
    def __init__(self, model, numbers):
        layers = [m for n, m in model.named_modules() if n.endswith("language_model.model.layers")]
        assert len(layers) == 1, "decoder layers not found"
        self.keep, self.queue, self.layer, self.now, generate = None, None, None, None, model.generate_output
        audio = model.input_processor.tokenizer.convert_tokens_to_ids("<|AUDIO|>")

        def generate_with_tokens(batch, **kw):
            ids = batch["input_ids"]; at = (ids[0] == audio).nonzero()
            assert ids.shape[0] == 1 and len(at) == 1 and bool(batch["attention_mask"].all()), "one clip with one audio, no padding"
            self.start, self.closing = int(at[0]), ids.shape[1] - 1 - int(at[0])
            self.now = self.queue.pop(0) if self.queue is not None else None
            self.seen = {"closing": self.closing}
            out = generate(batch, **kw)
            if self.keep is not None: self.keep.append(self.seen)
            return out
        model.generate_output = generate_with_tokens
        layers[0][0].register_forward_pre_hook(self.before, with_kwargs=True)
        for n in numbers: layers[0][n - 1].register_forward_hook(self.hook(n))

    def before(self, _, args, kwargs):
        """Input of the first layer: nothing has seen the class list yet, so it must be equal for both prompts."""
        h = args[0] if args else kwargs["hidden_states"]
        if h.shape[1] > 1: self.seen["input"] = h[0, self.start:].detach().float().mean(-1).cpu()

    def hook(self, number):
        def act(_, __, out):
            h = out[0] if isinstance(out, tuple) else out
            if h.shape[1] == 1: return None                                      # the prompt pass only
            if self.keep is not None and number in self.wanted: self.seen[number] = h[0, self.start:].detach().cpu()
            if self.now is None or number != self.layer: return None
            new, tokens = self.now; new = new[number].to(h); h = h.clone(); c = self.closing
            if tokens == "all":
                n = min(h.shape[1] - self.start, len(new)) - c                   # audio tokens that both have
                h[0, self.start:self.start + n] = new[:n]
            h[0, -c:] = new[-c:]
            return (h, *out[1:]) if isinstance(out, tuple) else h
        return act


def main():
    p = argparse.ArgumentParser()
    for x in ("name", "maps", "source", "prompt", "clips", "out"): p.add_argument("--" + x, required=True)
    p.add_argument("--checkpoint", default="")
    p.add_argument("--layers", default="12,15,18,20")
    p.add_argument("--limit", type=int, default=0, help="test run: clips per task and group")
    a = p.parse_args(); layers = [int(x) for x in a.layers.split(",")]; middle = layers[len(layers) // 2]
    assert (a.source == "names") != (a.prompt == "names"), "one of the two prompts must be the regular one"

    # the clips of the earlier run
    chosen = {(r["task"], r["clip"]): r for r in json.load(open(a.clips)) if r["donor"] == "none"}
    clips = []
    for task in SPLITS:
        d, info = join_splits(task, 0); n = Counter(); idx = []
        for i, x in enumerate(info):
            r = chosen.get((task, x["clip"]))
            if r is None or (a.limit and n[r["group"]] >= a.limit): continue
            n[r["group"]] += 1; idx.append(i); assert r["gold"] == x["gold"]
            clips.append(dict(task=task, clip=x["clip"], gold=x["gold"], group=r["group"], before=r["before"]))
        if not idx: clips.append(dict(task=task, clip="", gold=info[0]["gold"], group=None))      # English: one clip that is not used, the loader wants every task
        data_utils._DATASET_CACHE[f"{task}_test"] = d.select(idx or [0])
    assert a.limit or sum(bool(c["group"]) for c in clips) == len(chosen)

    run = load_model(a.name, a.checkpoint, ["names", a.prompt if a.source == "names" else a.source], a.maps); tap = Tokens(run.model, layers)

    def ask(prompt, keep=(), layer=None, queue=None):
        """Answers of all clips with this prompt, and the states of the layers in `keep`."""
        run.config.symbol_config.validation_modes = "original" if prompt == "names" else "fixed"
        tap.keep, tap.wanted, tap.layer, tap.queue = ([] if keep else None), keep, layer, queue
        _, _, P = run.run_comprehensive_inference()
        assert len(P) == len(clips) and not tap.queue and all(x["dataset_type"] == c["task"] and x["true_label"].lower() == c["gold"] for x, c in zip(P, clips))
        assert all((x["validation_mode"] == "original") == (prompt == "names") for x in P)
        return [x["raw_prediction"] for x in P], tap.keep

    strong_raw, strong = ask(a.source, keep=layers)
    weak_raw, weak = ask(a.prompt, keep=[middle])
    used = [i for i, c in enumerate(clips) if c["group"]]
    for i in used:                                                               # the same tokens in both prompts
        s, w = strong[i], weak[i]
        assert s["closing"] == w["closing"] and s["input"].shape == w["input"].shape and torch.allclose(s["input"], w["input"], atol=1e-3), f"tokens do not line up, clip {i}"
    ok = np.mean([read_answer(strong_raw[i], clips[i]["task"], a.source)[0] == clips[i]["gold"] for i in used])
    same = np.mean([read_answer(weak_raw[i], clips[i]["task"], a.prompt)[0] == clips[i]["before"] for i in used])
    print(f"RESULT check: tokens line up in {len(used)} clips ({strong[used[0]]['closing']} closing tokens) | strong prompt right {100 * ok:.1f}% | weak prompt same answer as saved {100 * same:.1f}%", flush=True)
    assert min(ok, same) >= 0.95, "the answers do not match the saved ones"

    # control: the clip of another class that is at least as long and closest in length
    size = lambda i: len(strong[i]["input"]); short = 0
    for i in used:
        c = clips[i]; others = [j for j in used if clips[j]["task"] == c["task"] and clips[j]["gold"] not in (c["gold"], c["before"])]
        longer = [j for j in others if size(j) >= size(i)]; short += not longer
        c["other"] = min(longer, key=size) if longer else max(others, key=size); c["donor_gold"] = clips[c["other"]]["gold"]
    print(f"RESULT control: {short} of {len(used)} clips have no longer clip of another class, there the last audio tokens stay unchanged", flush=True)

    rows = []
    for layer, donor, tokens in [(middle, "self", "all")] + [(l, d, t) for l in layers for t in ("all", "closing") for d in ("same", "other")]:
        pick = {"self": lambda i: weak[i], "same": lambda i: strong[i], "other": lambda i: strong[clips[i]["other"]]}[donor]
        raw, _ = ask(a.prompt, layer=layer, queue=[(pick(i), tokens) if c["group"] else None for i, c in enumerate(clips)])
        new = []
        for i in used:
            c = clips[i]; y, as_shown = read_answer(raw[i], c["task"], a.prompt)
            new.append({k: c[k] for k in ("task", "clip", "group", "gold", "before", "donor_gold")} | dict(layer=layer, donor=donor, tokens=tokens, raw=raw[i], answer=y, as_shown=as_shown))
        rows += new
        for t in TEST:
            for g in ("fix", "keep"):
                X = [r for r in new if r["task"] == t and r["group"] == g]; pc = lambda f: 100 * np.mean([f(r) for r in X])
                if X: print(f"RESULT layer {layer} {tokens:7} {donor:5} {t} {g:4} n={len(X):3}  right {pc(lambda r: r['answer'] == r['gold']):.0f}%  class of the other clip {pc(lambda r: r['answer'] == r['donor_gold']):.0f}%"
                            f"  not listed {pc(lambda r: r['answer'] == 'not listed'):.0f}%  right by the name of the other prompt {pc(lambda r: r['answer'] == r['gold'] and not r['as_shown']):.0f}%", flush=True)
        if donor == "self":
            same = np.mean([r["raw"] == weak_raw[i] for r, i in zip(new, used)]); print(f"RESULT check self: {100 * same:.1f}% identical answers", flush=True)
            assert same >= 0.95, "copying a clip's own states changes the answers"
    os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(rows, open(a.out, "w"))


if __name__ == "__main__":
    main()
