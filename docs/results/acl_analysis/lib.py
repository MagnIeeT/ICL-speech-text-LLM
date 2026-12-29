import json,glob,os,re,ast,sys
from collections import Counter,defaultdict
import numpy as np
T0=os.path.expanduser("~/training/symbol_training/"); M=T0+"metrics/"
S=os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,os.path.expanduser("~/ICL-speech-text-LLM/docs/results"))
from fresh import ck
IDS=json.load(open(S+"/ids.json")); TASKS=["ravdess_song","skit_s2i","minds14_fr","minds14_ko"]
MAP={n:json.load(open(T0+f"symbol_maps/{f}.json")) for n,f in(("sym","fixed_draw1"),("sym2","fixed_draw2"),("gen","generic_shuf1"))}
# definitions
R=os.path.expanduser("~/ICL-speech-text-LLM/config/data_config/")
def _d(f,k):
    s=open(R+f).read(); s=s[s.index(k):]; s=s[:s.index("Guidelines")]
    return {a.lower():b.strip().lower() for a,b in re.findall(r"^- (\w+): (.+)$",s,re.M)}
DEF={"ravdess_song":_d("ravdess_song_config.py",'prompt_template="""'),"skit_s2i":_d("skit_s2i_config.py",'prompt_template="""')}
DEF["minds14_fr"]=DEF["minds14_ko"]=_d("minds14_config.py",'_PROMPT = """')
LAB={t:list(DEF[t]) for t in TASKS}   # prompt order
LOGMAP={}
def logmap(run,which):
    """shown-name maps from the inference log; which = nth map per task"""
    day,n=run.split("/"); fs=glob.glob(T0+f"logs_inference/{day}/{n[:6]}*.log")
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
def canon(s): return re.sub(r"[^a-z0-9]+","_",s.strip().lower()).strip("_")
def compact(s): return re.sub(r"[^a-z0-9]","",s.lower())
def ed(a,b):
    p=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        q=[i]
        for j,y in enumerate(b,1): q.append(min(p[j]+1,q[-1]+1,p[j-1]+(x!=y)))
        p=q
    return p[-1]
EW={"neutral":"neutral","calm":"calm","relaxed":"calm","peaceful":"calm","happy":"happy","happiness":"happy","joy":"happy","joyful":"happy","sad":"sad","sadness":"sad","sorrow":"sad","sorrowful":"sad","angry":"angry","anger":"angry","rage":"angry","irritation":"angry","fear":"fearful","fearful":"fearful","terror":"fearful","anxiety":"fearful"}
def parse(raw,t,shown):
    """returns (kind, class). shown: class -> displayed name"""
    r=raw.strip().lower(); inv={compact(v):c for c,v in shown.items()}; cr=canon(r)
    if t=="skit_s2i" and cr=="unauthorized_transaction" : cr="unauthorised_transaction"
    if compact(cr) in inv: return "listed",inv[compact(cr)]   # cardIssues = card issues = card_issues
    toks=re.findall(r"[^\W_]+",r)
    head=compact(r.split(":")[0])
    if head in inv: return "listed+text",inv[head]
    own={compact(c):c for c in DEF[t]}
    if compact(cr) in own: return "hidden",own[compact(cr)]
    if len(cr)>=8:
        for c,d in DEF[t].items():
            if canon(d)==cr or canon(d) in cr or cr in canon(d): return "definition",c
    if t=="ravdess_song":
        for k in toks:
            if k in EW: return "hidden",EW[k]
    return "other",None
def rescue(raw,shown):
    """nearest shown name by edit distance if unique and close"""
    r=canon(raw.split(":")[0]); d=sorted((ed(r,canon(v)),c) for c,v in shown.items())
    L=max(len(r),1)
    if d[0][0]<d[1][0] and d[0][0]<=2 and len(r)<=8: return d[0][1]
    return None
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
