"""Extra: how far do the hidden states of two models differ, layer by layer? Same clips, same prompt. CPU only.

  python experiments/step1_probe/shift.py DIR OUT.json NAME NAME [NAME ...]      names as in save_states.py

distance   = 1 - cosine similarity of the two states of a clip, mean over clips. Mostly shows a shift that all clips share.
difference = 1 - linear CKA. Compares how the clips lie relative to each other, so a shared shift does not count. 0 = same.
"""
import itertools, json, sys
import numpy as np


def cka(a, b):
    a, b = a - a.mean(0), b - b.mean(0); a, b = a @ a.T, b @ b.T      # clips x clips, smaller than size x size
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def cosine(a, b): return float(np.mean((a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)))


def main():
    folder, dest, names = sys.argv[1], sys.argv[2], sys.argv[3:]
    rows = [json.load(open(f"{folder}/{n}.json")) for n in names]; H = [np.load(f"{folder}/{n}.npy", mmap_mode="r") for n in names]
    key = lambda R: [(r["task"], r["clip"], r["prompt"]) for r in R]
    assert all(key(R) == key(rows[0]) for R in rows), "the models did not see the same clips in the same order"
    col = {k: np.array([r[k] for r in rows[0]]) for k in ("task", "prompt")}; out = {}
    for task, prompt in itertools.product(("minds14_en", "minds14_fr", "minds14_ko"), ("names", "symbols1")):
        i = np.flatnonzero((col["task"] == task) & (col["prompt"] == prompt))
        for l in range(H[0].shape[1]):
            S = [np.asarray(h[i, l], dtype=np.float64) for h in H]
            for x, y in itertools.combinations(range(len(names)), 2):
                o = out.setdefault(f"{names[x]} vs {names[y]}|{task}|{prompt}", {"distance": [], "difference": []})
                o["distance"].append(round(1 - cosine(S[x], S[y]), 4)); o["difference"].append(round(1 - cka(S[x], S[y]), 4))
    json.dump(out, open(dest, "w"), indent=1)
    for k, v in out.items(): print(k, "\n  distance  ", v["distance"], "\n  difference", v["difference"])


if __name__ == "__main__":
    main()
