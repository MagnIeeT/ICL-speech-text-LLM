# Clips the same checkpoint gets right with names only: % still right with half the definitions, per task, with 95% bootstrap intervals over clips and runs. Usage: python known_name_per_task.py OUT.json
import contextlib,io,sys
with contextlib.redirect_stdout(io.StringIO()):
    from partial_definitions import *
rng=np.random.default_rng(0); O={}
def one(bb,st,t,runs,i=None):
    v=[]
    for s in runs:
        n=view(bb,st,s,"right","name",t)==G[t]; a=MD[bb,st,s,"both",t]==G[t]
        if i is not None: n,a=n[i],a[i]
        v.append(100*a[n].mean() if n.any() else np.nan)
    return np.nanmean(v)
fk="minds14_fr","minds14_ko"
for bb in bbs:
    for st in("IT","Sym","Flip"):
        D={t:[] for t in TASKS}
        for _ in range(1000):
            r=rng.integers(1,4,3)
            for t in TASKS: D[t].append(one(bb,st,t,r,rng.integers(0,len(G[t]),len(G[t]))))
        for t in TASKS:
            p=[one(bb,st,t,[s]) for s in SDS]; O[f"{bb}|{st}|{t}"]=dict(mean=float(np.mean(p)),std=float(np.std(p,ddof=1)),ci=[float(x) for x in np.percentile(D[t],[2.5,97.5])],n=float(np.mean([(view(bb,st,s,"right","name",t)==G[t]).sum() for s in SDS])))
        m=[np.mean([one(bb,st,t,[s]) for t in TASKS]) for s in SDS]; d=np.array(D[fk[0]])-np.array(D[fk[1]])
        O[f"{bb}|{st}|mean"]=dict(mean=float(np.mean(m)),std=float(np.std(m,ddof=1))); O[f"{bb}|{st}|fr-ko"]=dict(mean=O[f"{bb}|{st}|{fk[0]}"]["mean"]-O[f"{bb}|{st}|{fk[1]}"]["mean"],ci=[float(x) for x in np.percentile(d,[2.5,97.5])])
json.dump(O,open(sys.argv[1],"w"),indent=1)
for k,v in O.items(): print(k,{a:(np.round(b,0).tolist() if a=="ci" else round(b,1)) for a,b in v.items()})
