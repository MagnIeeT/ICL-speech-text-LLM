# Correct and wrong names: every number for the main results in macro F1 (x100), with 95% bootstrap intervals over clips and runs. Usage: python main_f1.py OUT.json
# Classes without clips are left out; invalid answers count as wrong. strict = only listed names count. DEF / NAME = % of answers that follow the definition / the name under wrong names.
from missing_definition import *
import sys
rng=np.random.default_rng(0); B=1000; STR=("base","IT","Sym","Flip"); sd=lambda st:(1,) if st=="base" else SDS
bbn={"qwen":"qa","af3":"af"}; g={t:np.asarray(G[t]) for t in TASKS}; K={t:len(LAB[t]) for t in TASKS}; Y1={}
def ix(t): return {c:i for i,c in enumerate(LAB[t])}
def base(bb,v,t):
    if v=="name": D=rows(prompt_run("no",bbn[bb],"base"),"original"); return np.array([ix(t).get(parse(D[x]["raw_prediction"],t,{k:k for k in LAB[t]})[1],-1) if x in D else -1 for x in BT[t]])
    return lab(bb,"base",1,{"both":"real"}.get(v,v),t)
for bb in bbs:
    for st in STR:
        for s in sd(st):
            for t in TASKS:
                for v in("both","name","gen","sym","half"):
                    if st=="base" and v!="half": Y1[bb,st,s,v,t]=base(bb,v,t)
                    else: Y1[bb,st,s,v,t]=np.asarray(MD[bb,st,s,"both",t] if v=="half" else view(bb,st,s,"right",v,t))
                for v in("gen","sym"):
                    q=P[(bb,st,s)][v]; Y1[bb,st,s,v+"_strict",t]=np.array([ix(t).get(q[x][1],-1) if x in q and q[x][0].startswith("listed") else -1 for x in BT[t]])
def f1(p,y,k):
    ok=p>=0; tp=np.bincount(y[p==y],minlength=k); n=np.bincount(y,minlength=k); m=np.bincount(p[ok],minlength=k); h=n>0
    return 100*(2*tp[h]/(n[h]+m[h])).mean()
def mean_ci(bb,parts,same=True):
    """mean over runs and tasks of sum(sign*F1); parts = (sign, strategy, prompt or {task: prompt}); one clip draw per task, runs drawn per strategy"""
    def val(idx,run): return np.mean([sum(c*f1(Y1[bb,st,run[st],v[t] if isinstance(v,dict) else v,t][idx[t]],g[t][idx[t]],K[t]) for c,st,v in parts) for t in TASKS])
    full={t:np.arange(len(g[t])) for t in TASKS}; S_=sorted({p[1] for p in parts})
    pt=[val(full,{st:(s if st!="base" else 1) for st in S_}) for s in SDS]; o=[]
    for _ in range(B):
        idx={t:rng.integers(0,len(g[t]),len(g[t])) for t in TASKS}; d={st:[int(x) for x in rng.integers(1,4,3)] if st!="base" else [1]*3 for st in S_}
        o.append(np.mean([val(idx,{st:d[st][j] for st in S_}) for j in range(3)]))
    return dict(mean=float(np.mean(pt)),std=float(np.std(pt,ddof=1)),ci=[float(x) for x in np.percentile(o,[2.5,97.5])])
if __name__=="__main__":
    R={"per_task":{},"mean":{},"wrong":{},"diff":{},"gain_best":{}}
    for bb in bbs:
        for st in STR:
            for v in("both","name","gen","sym","half","gen_strict","sym_strict"):
                if (bb,st,1,v,TASKS[0]) not in Y1: continue
                a=np.array([[f1(Y1[bb,st,s,v,t],g[t],K[t]) for t in TASKS] for s in sd(st)]); q=lambda x:[float(np.mean(x)),float(np.std(x,ddof=1)) if len(x)>1 else None]
                R["mean"][f"{bb}|{st}|{v}"]=q(a.mean(1))
                for j,t in enumerate(TASKS): R["per_task"][f"{bb}|{st}|{v}|{t}"]=q(a[:,j])
            w=np.array([[X[(bb,st,s,t)][3:].mean(1) for t in TASKS] for s in sd(st)]); w=w*(100 if w.max()<=1 else 1)
            for j,n in enumerate(("DEF","NAME")): R["wrong"][f"{bb}|{st}|{n}"]=q(w[:,:,j].mean(1)); R["wrong"].update({f"{bb}|{st}|{n}|{t}":q(w[:,i,j]) for i,t in enumerate(TASKS)})
        for st in("IT","Sym","Flip"):
            R["diff"][f"{bb}|{st}|half-name"]=mean_ci(bb,[(1,st,"half"),(-1,st,"name")])
            b={t:max(("name","gen","sym"),key=lambda v:R["per_task"][f"{bb}|{st}|{v}|{t}"][0]) for t in TASKS}; R["gain_best"][f"{bb}|{st}"]=b
            R["diff"][f"{bb}|{st}|gain"]=mean_ci(bb,[(1,st,"both"),(-1,st,b)])
        for st in("Sym","Flip"):
            for v in("both","half","name","gen"): R["diff"][f"{bb}|IT-{st}|{v}"]=mean_ci(bb,[(1,"IT",v),(-1,st,v)])
    for bb in bbs:   # last, so that the random draws of the intervals above do not change
        R["diff"][f"{bb}|base|half-name"]=mean_ci(bb,[(1,"base","half"),(-1,"base","name")])
        for st in("Sym","Flip"): R["diff"][f"{bb}|{st}-base|half-name"]=mean_ci(bb,[(1,st,"half"),(-1,st,"name"),(-1,"base","half"),(1,"base","name")])
    json.dump(R,open(sys.argv[1],"w"),indent=1)
    for k in("mean","wrong"): print(k); [print("  ",a,b) for a,b in R[k].items() if a.count("|")==2]
    print("diff"); [print("  ",a,round(b["mean"],1),"±",round(b["std"],1),np.round(b["ci"],1)) for a,b in R["diff"].items()]
