import sys,glob,json,os,re,io,contextlib
sys.path.insert(0,os.path.expanduser("~/ICL-speech-text-LLM/analysis/paper"))
with contextlib.redirect_stdout(io.StringIO()):
    import fresh
from fresh import ck
from difficulty import M,GEN
from collections import Counter
T="ravdess_song"
def raw(run,mode):
    d=json.load(open(glob.glob(f"{M}/{run}/*_p.json")[0]))
    return [x for x in d if x["dataset_type"]==T and x["validation_mode"]==mode]
W={"neutral":"neutral","calm":"calm","relaxed":"calm","peaceful":"calm","happy":"happy","happiness":"happy","joy":"happy","sad":"sad","sadness":"sad","sorrow":"sad","angry":"angry","anger":"angry","rage":"angry","irritation":"angry","fear":"fearful","fearful":"fearful","terror":"fearful","anxiety":"fearful","disgust":"disgust"}
DEF={"no distinct emotional state":"neutral","a relaxed, peaceful state":"calm","happiness or positive excitement":"happy","sorrow or disappointment":"sad","irritation or rage":"angry","terror or anxiety":"fearful"}
def kind(x,n):
    r=x["raw_prediction"].strip().lower(); g=x["true_label"].strip().lower(); p=x["predicted_label"].strip().lower()
    labs=set(DEF.values())
    if p in labs and (n=="real" or r not in W): return "shown",p
    for d,c in DEF.items():
        if d in r: return "defcopy",c
    ws=[W[w] for w in re.findall("[a-z]+",r) if w in W]
    if ws: return "word",ws[0]
    return "junk",None
S=[(b,st,s,ck(b,st,s)) for b in("qwen","af3") for st in("IT","Sym","Flip") for s in(1,2,3)]
S.append(("af3","base",0,{"real":("2026-12-20/af_nt_base","original"),"sym":("2026-12-20/af_nt_base","fixed"),"gen":("2026-12-20/af_nt_base",GEN)}))
ref=None
for b,st,s,c in S:
    R={}
    for n,v in c.items():
        d=raw(*v); R[n]=d
        o=[(x["text"],x["true_label"].lower()) for x in d]
        if ref is None: ref=o
        if o!=ref: print("ORDER DIFF",b,st,s,n)
    out=[]
    for n in("real","sym","gen"):
        K=[kind(x,n) for x in R[n]]; N=len(K); g=[x["true_label"].lower() for x in R[n]]
        cnt=Counter(k for k,_ in K)
        strict=sum(k=="shown" and p==y for (k,p),y in zip(K,g))/N
        len_=sum(p==y for (k,p),y in zip(K,g))/N
        w=[(p,y,x) for (k,p),y,x in zip(K,g,R["real"]) if k=="word"]
        wa=sum(p==y for p,y,_ in w)/len(w) if w else float('nan')
        out.append(f"{n}: "+" ".join(f"{k}={cnt[k]/N:.0%}" for k in("shown","word","defcopy","junk"))+f" acc strict={strict:.2f} lenient={len_:.2f}")
    print(b,st,s," | ".join(out))
    if st in("IT","base"): print("    top raw sym",Counter(x["raw_prediction"][:30] for x in R["sym"]).most_common(7),"\n    top raw gen",Counter(x["raw_prediction"][:30] for x in R["gen"]).most_common(7))
d=raw(*ck("qwen","IT",1)["real"])
print("dup check",[ (x["text"][:12],x["true_label"],x["raw_prediction"],x["symbol_log_prob"]) for x in d[:8]], Counter(x["true_label"] for x in d))
