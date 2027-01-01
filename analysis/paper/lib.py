import json,glob,os,re,ast,sys
from collections import Counter,defaultdict
import numpy as np
T0=os.path.expanduser("~/training/symbol_training/"); M=T0+"metrics/"
S=os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,S)
from fresh import ck
IDS=json.load(open(S+"/ids.json")); TASKS=["ravdess_song","skit_s2i","minds14_fr","minds14_ko"]
from answer_rules import *
from answer_rules import _d
LAB={t:list(DEF[t]) for t in TASKS}   # prompt order
LOGMAP={}
def logmap(run,which):
    """shown-name maps from the inference log; which = nth map per task"""
    day,n=run.split("/"); fs=glob.glob(T0+f"logs_inference/{day}/{n.rstrip('_*')}*.log")
    out=defaultdict(list)
    for f in fs:
        for t,m in re.findall(r"VAL \[(\w+)\] symbol mapping: (\{.*?\})",open(f,errors="ignore").read()):
            m=ast.literal_eval(m)
            if m not in out[t]: out[t].append(m)
    return out
_c={}
def rows(run,mode):
    """{(task, idx in dataset): raw row} aligned to dataset order; tolerates dropped rows"""
    k=glob.glob(M+run+"/*_p.json"); assert len(k)==1,(run,k)
    if k[0] not in _c: _c[k[0]]=json.load(open(k[0]))
    out={}
    for t in TASKS:
        ds=IDS[t]; j=0
        for x in _c[k[0]]:
            if x["dataset_type"]!=t or x["validation_mode"]!=mode: continue
            while j<len(ds) and x["text"].strip()!=ds[j]["text"].strip(): j+=1
            assert j<len(ds),(run,t); out[(t,j)]=x; j+=1
    return out
# keep first copy of each audio
KEEP=set()
for t in TASKS:
    seen=set()
    for i,x in enumerate(IDS[t]):
        if x["audio"] not in seen: seen.add(x["audio"]); KEEP.add((t,i))
GOLD={(t,i):x["gold"] for t in TASKS for i,x in enumerate(IDS[t])}
RUNS={}  # (bb,strat,seed) -> {naming:(run,mode,shown maps fn)}
def core():
    out={}
    for bb in("qwen","af3"):
        for st in("base","IT","Sym","Flip"):
            for s in((1,) if st=="base" else (1,2,3)): out[(bb,st,s)]=ck(bb,st,s)
    for s in(1,2,3): out[("qwen","DefCheck",s)]={"real":(f"2026-11-25/fx_A2_s{s}_d1","original"),"sym":(f"2026-11-25/fx_A2_s{s}_d1","fixed"),"sym2":(f"2026-11-25/fx_A2_s{s}_d2","fixed"),"gen":(f"2026-11-25/gl_A2_s{s}_g1","fixed")}
    out[("qwen","Mixed",1)]={"real":("2026-11-28/nt_A0sym","original"),"sym":("2026-11-28/nt_A0sym","fixed"),"gen":("2026-11-28/nt_A0sym","fixed_generic_shuf1")}
    for s in(1,2,3): out[("qwen","Sym",s)]["sym2"]=(f"2026-11-25/fx_Sym_s{s}_d2","fixed")
    return out
def shown(n,t): return {c:c for c in LAB[t]} if n=="real" else {k.lower():v for k,v in MAP[n][t].items()}
def table():
    """P[(bb,st,s)][naming][(t,i)] = (kind,class,rescued class,raw)"""
    P={}
    for k,c in core().items():
        P[k]={}
        for n,(run,mode) in c.items():
            P[k][n]={}
            for key,x in rows(run,mode).items():
                if key not in KEEP: continue
                sh=shown(n,key[0]); kd,cl=parse(x["raw_prediction"],key[0],sh)
                rs=cl if kd.startswith("listed") else (rescue(x["raw_prediction"],sh) if kd=="other" and n!="real" else None)
                P[k][n][key]=(kd,cl,rs,x["raw_prediction"])
    return P
