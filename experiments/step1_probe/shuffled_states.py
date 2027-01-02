"""Answers and hidden states when the symbols are shuffled: always the same 14 symbols, but every clip gets its own assignment to the classes.

With a fixed list a class always has the same symbol, so a probe that finds the class would seem to find the symbol. Here the class says nothing about the symbol.
Each clip is asked ROUNDS times, and its class has another symbol each time. Pool: the symbols of MInDS English, set 1, for all three languages.
Clips, states and decoding as in save_states.py. The order of the classes in the prompt does not change, only their symbols.

Checked for every prompt, on the decoded text that the model reads: each definition stands next to the symbol that this clip should have.

  python experiments/step1_probe/shuffled_states.py --name qa_IT_s1 --checkpoint X.pt --maps DIR --out DIR

Writes OUT/NAME.npy (answers x layers x size, float16) and OUT/NAME.json (one row per answer, with its symbols).
"""
import argparse, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scoring import read_shown
from save_states import MAPS, SPLITS, join_splits, load_model, record_states       # before the other imports: it reads .env
import numpy as np
from collections import Counter
from config.data_config.master_config import DatasetType, get_dataset_config
from dataload import data_utils
from dataload.multi_task_dataset import BaseMultiTaskDataset

LINE = re.compile(r"(?m)^[ \t]*-[ \t]*([^:\n]+?)[ \t]*:[ \t]*(.+?)[ \t]*$")       # "- name: definition"


def symbols_of(clip, number, classes, pool):
    """{class: symbol} of a clip in a round. A random order per clip, moved by one in each round, so that a class never keeps its symbol."""
    order = np.random.default_rng(int(clip[:12], 16)).permutation(len(pool))
    return {c: pool[(order[i] + number) % len(pool)] for i, c in enumerate(classes)}


def main():
    p = argparse.ArgumentParser()
    for x in ("name", "maps", "out"): p.add_argument("--" + x, required=True)
    p.add_argument("--checkpoint", default="", help="empty = pre-trained model")
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--limit", type=int, default=0, help="test run: clips per task")
    a = p.parse_args()

    first = json.load(open(f"{a.maps}/{MAPS['symbols1']}.json"))["minds14_en"]; classes, pool = sorted(first), sorted(first.values())
    assert len(set(pool)) == len(classes) == 14
    clips, table = [], {}
    for task in SPLITS:
        d, info = join_splits(task, 0)
        if a.limit:                                                              # spread over the classes, the clips are sorted by class
            idx = np.linspace(0, len(info) - 1, a.limit).astype(int).tolist(); d, info = d.select(idx), [info[i] for i in idx]
        data_utils._DATASET_CACHE[f"{task}_test"] = d; clips += [dict(task=task, **x) for x in info]
        table[task] = [[symbols_of(x["clip"], r, classes, pool) for x in info] for r in range(a.rounds)]
    meaning = {t: {text: c.lower() for c, text in LINE.findall(get_dataset_config(DatasetType(t)).prompt_template)} for t in SPLITS}
    for t, m in meaning.items(): assert sorted(m.values()) == classes, (t, m)     # one definition per class

    run = load_model(a.name, a.checkpoint, ["symbols1"], a.maps)
    for t in SPLITS: run.current_mappings[t] = dict(first)                       # start: one list for all, replaced for every clip below
    now, plain = {"round": 0}, BaseMultiTaskDataset.__getitem__

    def own_symbols(self, i):
        t = self.dataset_type.value; self._symbol_maps = {t: table[t][now["round"]][i]}
        return plain(self, i)
    BaseMultiTaskDataset.__getitem__ = own_symbols                               # the loader's workers start in each round, so they see the round

    states, texts = record_states(run.model), []; generate = run.model.generate_output

    def keep_text(batch, **kw):
        texts.append(run.validator.tokenizer.decode(batch["input_ids"][0], skip_special_tokens=False)); return generate(batch, **kw)
    run.model.generate_output = keep_text

    back, rows = {s: c for c, s in first.items()}, []
    for number in range(a.rounds):
        now["round"] = number; _, _, P = run.run_comprehensive_inference()
        assert len(P) == len(clips) and len(states) == len(texts) == (number + 1) * len(clips), (len(P), len(states), len(texts))
        at = Counter()
        for c, x, (raw, _), text in zip(clips, P, states[-len(clips):], texts[-len(clips):]):
            t = c["task"]; want = table[t][number][at[t]]; at[t] += 1
            read = {meaning[t][d]: s for s, d in LINE.findall(text) if d in meaning[t]}
            assert read == want, ("the prompt has other symbols than planned", c, read, want)
            assert not any(re.search(rf"\b{k}\b", text) for k in classes if "_" in k), ("a real class name is in the prompt", c)
            assert x["raw_prediction"] == raw and x["dataset_type"] == t and back[want[c["gold"]]] == x["true_label"].lower(), ("clip and answer do not belong together", c, x)
            answer = read_shown(raw, t, want)[0]
            rows.append(dict(c, round=number, symbols=want, right=want[c["gold"]], raw=raw, answer=answer, said=want.get(answer, "not listed")))

    # what the log should show
    print(f"RESULT check: {len(rows)} prompts, each with the planned symbol next to every definition; the same answers, clips and labels", flush=True)
    for i in (0, len(clips)): print(f"RESULT prompt of clip {rows[i]['clip'][:6]} ({rows[i]['gold']}), round {rows[i]['round']}:\n" + re.sub(r"(<\|AUDIO\|>)+", "<|AUDIO|>...", texts[i]), flush=True)
    for i in np.linspace(0, len(clips) - 1, 6).astype(int):
        print(f"RESULT clip {clips[i]['task']} {clips[i]['clip'][:6]} {clips[i]['gold']}: right symbol per round " + ", ".join(rows[i + r * len(clips)]["right"] + " (said " + rows[i + r * len(clips)]["raw"] + ")" for r in range(a.rounds)), flush=True)
    both = Counter((r["gold"], r["right"]) for r in rows); uses = Counter(r["right"] for r in rows)
    print(f"RESULT symbols: each is the right one {min(uses[s] for s in pool)} to {max(uses.values())} times; {len(both)} of {14 * 14} class-symbol pairs occur, the most common one {max(both.values())} times", flush=True)
    for t in SPLITS:
        R = [r for r in rows if r["task"] == t]; print(f"RESULT {a.name} {t} n={len(R)}: accuracy {100 * np.mean([r['answer'] == r['gold'] for r in R]):.1f}, per round "
            + " ".join(f"{100 * np.mean([r['answer'] == r['gold'] for r in R if r['round'] == k]):.1f}" for k in range(a.rounds)) + f", not listed {100 * np.mean([r['answer'] == 'not listed' for r in R]):.1f}%", flush=True)

    h = np.stack([s for _, s in states]); assert np.isfinite(h).all() and len(h) == len(rows)
    os.makedirs(a.out, exist_ok=True); np.save(f"{a.out}/{a.name}.npy", h); json.dump(rows, open(f"{a.out}/{a.name}.json", "w"))
    print("saved", a.name, h.shape, flush=True)


if __name__ == "__main__":
    main()
