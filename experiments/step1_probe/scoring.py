"""The class that an answer names, with the rules of the first paper (analysis/paper/answer_rules.py): cardIssues counts as card_issues,
a real class name or a definition counts for its class, a symbol with a small spelling mistake counts for the nearest one."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "analysis", "paper"))
from answer_rules import DEF, T0, parse, rescue
import json

FILES = {"symbols1": "fixed_draw1", "symbols2": "fixed_draw2", "labels1": "generic_shuf1", "labels2": "generic_shuf2"}
DEF["minds14_en"] = DEF["minds14_fr"]          # same classes and definitions
_maps = {p: json.load(open(f"{T0}symbol_maps/{f}.json")) for p, f in FILES.items()}


def read_shown(raw, task, shown, renamed=True):
    """(class or "not listed", True if it was named as in this prompt and not, for example, by its real name under symbols). shown: {class: name in the prompt}."""
    kind, cls = parse(raw, task, shown)
    if kind == "other" and renamed: cls, kind = rescue(raw, shown), "listed"
    return cls or "not listed", bool(cls) and kind != "hidden"


def read_answer(raw, task, prompt):
    shown = {c: c for c in DEF[task]} if prompt == "names" else {k.lower(): v for k, v in _maps[prompt][task].items()}
    return read_shown(raw, task, shown, prompt != "names")


def answer_class(raw, task, prompt): return read_answer(raw, task, prompt)[0]
