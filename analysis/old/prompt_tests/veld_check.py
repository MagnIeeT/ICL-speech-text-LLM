from lib import *
# 1. what does "veld" stand for?
for grp,rs in {"IT speech":["164956","165004"],"base speech":["164934"],"IT text":["171718","171827"],"base text":["171628"]}.items():
    c=Counter()
    for r in rs:
        for x in json.load(open(glob.glob(M+f"2026-08-11/{r}*/*_p.json")[0])):
            if x["dataset_type"].endswith("_sym"): c[((x["raw_prediction"] or "").strip().lower()=="veld",x["true_label"])]+=1
    v={k[1]:n for k,n in c.items() if k[0]}; print(grp,"'veld' answers by true class:",v,"share vfeld %.2f"%(v.get("vfeld",0)/sum(v.values())), "| base rate of vfeld in data %.2f"%(sum(n for k,n in c.items() if k[1]=="vfeld")/sum(c.values())))
# 2. does the model notice the conflict? probability of the SAME answer word with matching vs wrong definitions
F={"base":["2026-09-02/153300_*"],"IT":["2026-09-02/151142_*","2026-09-02/151202_*","2026-09-02/152553_*"],"Sym":["2026-09-02/152609_*","2026-09-02/152628_*","2026-09-02/152838_*"],"Flip":["2026-09-03/015906_*","2026-09-03/020043_*","2026-09-03/020129_*"]}
from fresh import ck
import math
rng=np.random.default_rng(0)
lp=lambda x:float(x["symbol_log_prob"]) if x["symbol_log_prob"] not in (None,"","None") else np.nan
print("\nclips right with matching definitions and still answered with the same (now wrong) name: probability of that answer before -> in conflict")
for ts,nm in((TASKS[1:],"banking"),(TASKS[:1],"emotion")):
  for st,rs in F.items():
    o=[];un=[]
    for s,r in enumerate(rs,1):
        run,mode=ck("af3",st,s)["real"]; A=rows(run,mode); D=rows(r,"flipped"); L=logmap(r,0)
        a=[];b=[];cd=[];cn=[]
        for x in KEEP:
            if x[0] not in ts or x not in A or x not in D: continue
            t=x[0]; idn={k:k for k in LAB[t]}; m={k.lower():v.lower() for k,v in L[t][0].items()}
            pa=parse(A[x]["raw_prediction"],t,idn)[1]; pd=parse(D[x]["raw_prediction"],t,idn)[1]
            if pa!=GOLD[x] or np.isnan(lp(A[x])) or np.isnan(lp(D[x])): continue
            if pd==GOLD[x] and A[x]["raw_prediction"].strip().lower()==D[x]["raw_prediction"].strip().lower(): a.append(math.exp(lp(A[x]))); b.append(math.exp(lp(D[x])))
            if pd==m[GOLD[x]]: cd.append(math.exp(lp(D[x])))
        if len(a)>=10: o.append((np.mean(a),np.mean(b),np.mean(np.array(b)<np.array(a)),len(a),np.mean(cd) if cd else np.nan,len(cd)))
    if o: print(f"  {nm} {st:5}"," ".join(f"[{p[0]:.2f} -> {p[1]:.2f}, lower on {p[2]:.0%}, n={p[3]} | DEF answers conf {p[4]:.2f} n={p[5]}]" for p in o))
