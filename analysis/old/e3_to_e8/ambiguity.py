"""Does the name decide more often on ambiguous audio? RAVDESS-Song intensity as a human-defined proxy.

RAVDESS actors recorded each emotion at normal and strong intensity (4th field of the file id).
Normal-intensity clips are harder to recognise, so they should be where real and generic names disagree.
Neutral is excluded because it has normal intensity only. Agreement is over items whose label1 answer is on-list.
AF3 seeds are pooled. Usage: python analysis/old/e3_to_e8/ambiguity.py  (needs the `datasets` package)
"""
import sys
from collections import defaultdict
from datasets import load_from_disk
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from name_bias import SOURCES, load, aligned

ds = load_from_disk("/home/aneeraj/data/ravdess_song_test_5fewshots").remove_columns(["audio"])
INTENSITY = ["normal" if i.split("-")[3] == "01" else "strong" for i in ds["id"]]
T = "ravdess_song"


def main():
    print(f"{'backbone':8} {'model':9} {'int.':7} {'n':>4} {'agree':>6} {'acc real':>9} {'acc gen':>8}")
    for backbone, models in SOURCES.items():
        groups = defaultdict(list)
        for name, src in models.items():
            if "label1" not in src:
                continue
            groups[name.split("_s")[0]].append(src)
        for name, srcs in groups.items():
            stats = defaultdict(lambda: [0, 0, 0, 0])  # n, agree, correct real, correct label1
            for src in srcs:
                real, gen = load(*src["real"])[T], load(*src["label1"])[T]
                assert aligned(real, gen) and len(real) == len(INTENSITY)
                assert all(r["text"] == t for r, t in zip(real, ds["text"]))
                labs = {x["gold"] for x in real}
                for r, g, it in zip(real, gen, INTENSITY):
                    if r["gold"] == "neutral" or g["pred"] not in labs:
                        continue
                    s = stats[it]
                    s[0] += 1; s[1] += r["pred"] == g["pred"]; s[2] += r["pred"] == r["gold"]; s[3] += g["pred"] == g["gold"]
            if sum(s[0] for s in stats.values()) < 0.5 * len(srcs) * 240:
                print(f"{backbone:8} {name:9} skipped: under half of label1 answers on-list")
                continue
            for it in ("strong", "normal"):
                n, a, cr, cg = stats[it]
                print(f"{backbone:8} {name:9} {it:7} {n:4d} {a/n:6.0%} {cr/n:9.0%} {cg/n:8.0%}")


if __name__ == "__main__":
    main()
