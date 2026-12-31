# Analysis scripts

They read saved predictions, no GPU needed. Predictions are expected in `~/training/symbol_training/`.

## `paper/`: used by the label-prior paper

| Script | Used for |
|---|---|
| `main_f1.py` | Main F1 results: main table, per-task table, intervals, wrong names, both figures |
| `known_name_per_task.py` | Known names kept when half the definitions are given |
| `known_name_lost.py` | Where the lost answers go (text) |
| `two_words.py` | The two label words that hurt Sym on Qwen2-Audio |
| `vote_classes.py` | Voting table |
| `short_ablations.py` | Calibration and Mixed training tables |
| `make_ids.py` | Makes the clip list `ids.json` (not in git), run once |

The other files there are helpers that these scripts import.
`fresh.py` lists which saved run belongs to each model, strategy, run and prompt. `main_f1.py` also needs the logs of the wrong-name runs (`cf_*`), for the name mapping.

```bash
cd analysis/paper
python make_ids.py ids.json      # once, needs the test data
python main_f1.py main_f1.json   # same form for the other scripts that write JSON
```

## `old/`: not used by the paper

| Folder | What |
|---|---|
| `prompt_tests/` | Other checks on the same predictions |
| `e3_to_e8/` | November and December experiments E3 to E8 |
| `e0/` | First pilot, audio against transcript |
| `symbol_vocab/` | August work on choosing symbols, with its JSON files |

Some of these import helpers from `paper/`. Run them with `PYTHONPATH=<repo>/analysis/paper`.
