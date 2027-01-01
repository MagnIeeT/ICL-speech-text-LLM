"""Part A, step 1: ask the model about every MInDS clip and save its answer and its hidden states.

Hidden state = output of each decoder layer at the last prompt token, just before the first answer token.
Clips: English validation + test (the English train clips were used for fine-tuning), all French and Korean clips.
Names in the prompt (--prompts): names = regular, symbols1/2 = two symbol sets, labels1/2 = label1..N in two orders. Prompts, model loading and decoding are those of inference.py.

  python experiments/step1_probe/save_states.py --name qa_IT_s1 --checkpoint .../lora_epoch3_periodic.pt --maps DIR --out DIR

Writes OUT/NAME.npy (answers x layers x size, float16) and OUT/NAME.json (one row per answer, same order).
"""
import argparse, hashlib, json, os, sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from inference import InferenceOrchestrator      # first: it reads .env
import numpy as np
import torch
from datasets import Audio, concatenate_datasets, load_from_disk
from config.data_config.master_config import DatasetSplit, DatasetType, get_dataset_config
from dataload import data_utils

MAPS = {"symbols1": "fixed_draw1", "symbols2": "fixed_draw2", "labels1": "generic_shuf1", "labels2": "generic_shuf2"}
SPLITS = {"minds14_en": ("validation", "test"), "minds14_fr": ("train", "validation", "test"), "minds14_ko": ("train", "validation", "test")}


def join_splits(task, limit):
    """All clips of a task as one dataset, each recording once, and where each clip came from."""
    cfg, parts, info = get_dataset_config(DatasetType(task)), [], []
    for split in SPLITS[task]:
        d = load_from_disk(cfg.get_path(DatasetSplit(split)))
        parts.append(d)
        info += [dict(split=split, clip=hashlib.md5(a["bytes"]).hexdigest(), gold=str(g).lower())
                 for a, g in zip(d.cast_column("audio", Audio(decode=False))["audio"], d[cfg.completion_key])]
    seen, keep = set(), []
    for i, x in enumerate(info):                  # safety: no recording twice
        if x["clip"] not in seen:
            seen.add(x["clip"]); keep.append(i)
    if limit:                                     # test run: a few clips of each split
        n = Counter(); short = []
        for i in keep:
            n[info[i]["split"]] += 1
            if n[info[i]["split"]] <= limit: short.append(i)
        keep = short
    return concatenate_datasets(parts).select(keep), [info[i] for i in keep]


def record_states(model):
    """Keep the last prompt token of every decoder layer for each answer. Returns the list that fills up."""
    layers = [m for n, m in model.named_modules() if n.endswith("language_model.model.layers")]
    assert len(layers) == 1, "decoder layers not found"
    now, states, generate = {}, [], model.generate_output

    def hook(i):
        def keep(_, __, out):
            h = out[0] if isinstance(out, tuple) else out
            if h.shape[1] > 1: now[i] = h[0, -1].detach().to(torch.float16).cpu().numpy()   # the prompt pass, not the answer tokens
        return keep
    for i, layer in enumerate(layers[0]): layer.register_forward_hook(hook(i))

    def generate_and_keep(batch, **kw):
        assert batch["input_ids"].shape[0] == 1 and batch["attention_mask"][0, -1] == 1
        now.clear()
        out = generate(batch, **kw)
        assert len(now) == len(layers[0])
        states.append((out[0][0], np.stack([now[i] for i in range(len(now))])))
        return out
    model.generate_output = generate_and_keep
    return states


def load_model(name, checkpoint, prompts, maps):
    """The model with the clips and name maps, ready to answer. prompts: names first if it is included."""
    files = [f"{maps}/{MAPS[q]}.json" for q in prompts if q != "names"]
    modes = (["original"] if "names" in prompts else []) + (["fixed"] if files else [])
    run = InferenceOrchestrator(checkpoint_path=checkpoint, dataset_type="-".join(SPLITS), model_type="qwen", num_examples=0, run_name=name,
                                validation_modes=",".join(modes), num_workers=2, val_batch_size=1, symbol_map_file=",".join(files) or None)
    run.setup_model_and_data(run.load_checkpoint_and_config())
    run._apply_symbol_map_file()
    return run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--checkpoint", default="", help="empty = pre-trained model")
    p.add_argument("--maps", required=True, help="folder with the name maps")
    p.add_argument("--prompts", default="names,symbols1,symbols2")
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0, help="clips per split, 0 = all")
    a = p.parse_args(); prompts = a.prompts.split(",")
    assert "names" not in prompts[1:], "names must come first"

    info = {}
    for task in SPLITS:
        data_utils._DATASET_CACHE[f"{task}_test"], info[task] = join_splits(task, a.limit)   # used in place of the test split

    run = load_model(a.name, a.checkpoint, prompts, a.maps)
    states = record_states(run.model)
    _, _, preds = run.run_comprehensive_inference()

    # The answers must line up with the clips and with the states, otherwise stop.
    clips = [dict(task=t, **x) for t in SPLITS for x in info[t]]
    assert len(preds) == len(states) == len(prompts) * len(clips), (len(preds), len(states), len(clips))
    rows = []
    for i, (x, (text, _)) in enumerate(zip(preds, states)):
        c, prompt = clips[i % len(clips)], prompts[i // len(clips)]
        assert x["raw_prediction"] == text and x["dataset_type"] == c["task"] and x["true_label"].lower() == c["gold"] and (x["validation_mode"] == "original") == (prompt == "names"), i
        rows.append(dict(c, prompt=prompt, raw=text, answer=x["predicted_label"].lower()))
    h = np.stack([s for _, s in states])
    assert np.isfinite(h).all()
    os.makedirs(a.out, exist_ok=True)
    np.save(f"{a.out}/{a.name}.npy", h)
    json.dump(rows, open(f"{a.out}/{a.name}.json", "w"), indent=0)
    print("saved", a.name, h.shape, Counter((r["task"], r["split"]) for r in rows if r["prompt"] == prompts[0]))


if __name__ == "__main__":
    main()
