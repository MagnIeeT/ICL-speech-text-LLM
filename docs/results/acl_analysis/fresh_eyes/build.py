# builds cache.pkl: every prediction, parsed, with kind + class; flipped keeps name answered and definition class
import sys,pickle; sys.dont_write_bytecode=True
sys.path.insert(0,"/home/aneeraj/ICL-speech-text-LLM/docs/results/acl_analysis")
from lib import *
from fresh import AF3_FLIPPED
OUT=os.path.dirname(os.path.abspath(__file__))+"/cache.pkl"
def maps(bb,run):
    if bb=="af3": return {t:v for t,v in logmap(run,0).items()}
    txt=open(T0+f"logs_inference/2026-12-29/{run.split('/')[1]}.log",errors="ignore").read(); o=defaultdict(list)
    for t,m in re.findall(r"VAL \[(\w+)\] symbol mapping: (\{.*?\})",txt):
        m=ast.literal_eval(m)
        if m not in o[t]: o[t].append(m)
    return o
D={};PERM={}
for k,c in core().items():
    if k[1] in("DefCheck","Mixed"): continue
    for n,(run,mode) in c.items():
        d={}
        for key,x in rows(run,mode).items():
            if key not in KEEP: continue
            sh=shown(n,key[0]); kd,cl=parse(x["raw_prediction"],key[0],sh)
            rs=cl if kd.startswith("listed") else (rescue(x["raw_prediction"],sh) if kd=="other" and n!="real" else None)
            d[key]=dict(kind=kd,cls=cl or rs,rescued=bool(rs and not cl),raw=x["raw_prediction"],lp=x["symbol_log_prob"],text=x["text"])
        D[k+(n,)]=d
for bb in("qwen","af3"):
    for st in("base","IT","Sym","Flip"):
        for s in((1,) if st=="base" else (1,2,3)):
            run=AF3_FLIPPED[(st,s)] if bb=="af3" else "2026-12-29/cf_qa_"+("base" if st=="base" else f"{st}_s{s}")
            L=maps(bb,run); PERM[(bb,st,s)]=L
            print(bb,st,s,{t:len(v) for t,v in L.items()})
            d={}
            for key,x in rows(run,"flipped").items():
                if key not in KEEP: continue
                t=key[0]; idn={c:c for c in LAB[t]}; m={a.lower():b.lower() for a,b in L[t][0].items()}; inv={b:a for a,b in m.items()}
                kd,nm=parse(x["raw_prediction"],t,idn)
                d[key]=dict(kind=kd,name=nm,dcls=inv.get(nm),raw=x["raw_prediction"],pl=x["predicted_label"],lp=x["symbol_log_prob"],text=x["text"])
            D[(bb,st,s,"flip")]=d
pickle.dump(dict(D=D,PERM=PERM,GOLD={k:GOLD[k] for k in KEEP},LAB=LAB,DEF=DEF,MAP=MAP),open(OUT,"wb"))
# sanity: perms identical?
for t in TASKS:
    S_=defaultdict(list)
    for k,L in PERM.items(): S_[json.dumps({a.lower():b.lower() for a,b in L[t][0].items()},sort_keys=True)].append(k)
    print(t,len(S_),[(v) for v in S_.values()])
    print(next(iter(S_)))
# kinds
for k,d in D.items():
    c=Counter((key[0],x["kind"]) for key,x in d.items()); g=lambda t:" ".join(f"{kk}:{v}" for (tt,kk),v in sorted(c.items()) if tt==t)
    print(k,"|".join(g(t) for t in TASKS))
# check flip mapping against predicted_label
for k,d in D.items():
    if k[3]=="flip": print(k,"agree predicted_label==dcls",np.mean([x["pl"]==x["dcls"] for x in d.values() if x["kind"]=="listed"]))
