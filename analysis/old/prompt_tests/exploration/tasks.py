import sys,glob,json,os,re
R=os.path.expanduser("~/ICL-speech-text-LLM"); sys.path.insert(0,R+"/analysis/paper")
from fresh import ck
from difficulty import M,GEN
from collections import Counter
mp={n:json.load(open(os.path.expanduser(f"~/training/symbol_training/symbol_maps/{f}.json"))) for n,f in (("sym","fixed_draw1"),("gen","generic_shuf1"))}
src={"ravdess_song":"ravdess_song","cremad":"cremad","skit_s2i":"skit_s2i","minds14_en":"minds14","minds14_fr":"minds14","minds14_ko":"minds14","meld_emotion":"meld_emotion"}
def defs(t):
    s=open(f"{R}/config/data_config/{src[t]}_config.py").read()
    s=s[s.index('_PROMPT = """') if src[t]=="minds14" else s.index('prompt_template="""'):]; s=s[:s.index("Guidelines")]
    return {a.lower():b.strip().lower() for a,b in re.findall(r"^- (\w+): (.+)$",s,re.M)}
D={t:defs(t) for t in src}
EMO=set("neutral calm relaxed peaceful happy happiness joy joyful sad sadness sorrow angry anger rage irritation fear fearful terror anxiety disgust disgusted surprise surprised".split())
can=lambda s:re.sub(r"[^a-z0-9]+","_",s.strip().lower()).strip("_")
def kind(r,t,n):
    inv={v:k for k,v in mp[n][t].items()}; rl=r.strip().lower(); toks=re.findall(r"[^\W_]+",rl)
    if rl in inv: return "name",inv[rl]
    l=[inv[x] for x in toks if x in inv]
    if l: return "name+text",l[0]
    if can(r) in D[t]: return "hidden",can(r)
    for c,d in D[t].items():
        if can(d) in can(r) or (len(can(r))>12 and can(r) in can(d)): return "defn",c
    if t in("ravdess_song","cremad","meld_emotion") and any(x in EMO for x in toks): return "hidden",None
    if len(toks)==1 and len(rl)<=9: return "short/misspelt",None
    return "freetext",None
def show(tag,c,tasks):
    for n in("sym","gen"):
        run,mode=c[n]; fs=glob.glob(f"{M}/{run}/*_p.json")
        if len(fs)!=1: print(tag,n,"missing",run); continue
        A=json.load(open(fs[0]))
        for t in tasks:
            d=[x for x in A if x["dataset_type"]==t and x["validation_mode"]==mode]
            if not d: continue
            K=[kind(x["raw_prediction"],t,n) for x in d]; ct=Counter(k for k,_ in K)
            u=[(p,x["true_label"].lower()) for (k,p),x in zip(K,d) if k in("name","name+text")]
            print(f"{tag:12}{n} {t:13}"," ".join(f"{k}={v/len(d):.0%}" for k,v in ct.most_common()),f"| acc when name used {sum(a==b for a,b in u)}/{len(u)}", "| off:",Counter(x["raw_prediction"][:38] for x,(k,_) in zip(d,K) if k not in("name",)).most_common(3) if "base" in tag or "IT" in tag else "")
U=["ravdess_song","skit_s2i","minds14_fr","minds14_ko","cremad","minds14_en"]
for b in("qwen","af3"):
    show(b+" base",ck(b,"base"),U)
    for st in("IT","Sym","Flip"):
        for s in(1,2,3): show(f"{b} {st}{s}",ck(b,st,s),U)
    for st in("base","IT","Sym","Flip"):
        r=f"2026-12-21/meld_{'qa' if b=='qwen' else 'af'}_{st}"; show(f"{b} {st} MELD",{"sym":(r,"fixed"),"gen":(r,GEN)},["meld_emotion"])
