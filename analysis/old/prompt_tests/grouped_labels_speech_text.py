from lib import *
SP={"base":["164934"],"IT":["164956","165004"],"Sym":["165014","165029","165208"],"Demo":["165244","165351","165400"]}
TXT={"base":["171628"],"Sym":["171646","171656","171708"],"IT":["171718","171827"],"Demo":["171927","171938","171948"]}
def load(r): return json.load(open(glob.glob(M+f"2026-08-11/{r}*/*_p.json")[0]))
import re
for nm,R in(("first batch (165x)",SP),("second batch (17xx)",TXT)):
    print(nm)
    for st,rs in R.items():
        A=defaultdict(list); ex=Counter()
        for r in rs:
            D=load(r); labs=defaultdict(set)
            for x in D: labs[x["dataset_type"]].add(x["true_label"].strip().lower())
            acc=defaultdict(list); res=defaultdict(list); inv=defaultdict(list)
            for x in D:
                t=x["dataset_type"]; sty=t.split("_cat_")[1]; g=x["true_label"].strip().lower(); p=(x["raw_prediction"] or "").strip().lower(); p=p.split(":")[0].strip()
                acc[(sty,t)].append(p==g); inv[(sty,t)].append(p not in labs[t])
                q=p if p in labs[t] else (lambda d:d[0][1] if d[0][0]<=2 and (len(d)<2 or d[0][0]<d[1][0]) else None)(sorted((ed(p[:20],l),l) for l in labs[t]))
                res[(sty,t)].append(q==g)
                if p not in labs[t]: ex[(sty,p[:30])]+=1
            for sty in("mean","neu","sym"):
                A[sty].append((np.mean([np.mean(v) for k,v in acc.items() if k[0]==sty]),np.mean([np.mean(v) for k,v in res.items() if k[0]==sty]),np.mean([np.mean(v) for k,v in inv.items() if k[0]==sty])))
        print("  ",st," | ".join(f"{k}: acc {np.mean([a[0] for a in v]):.2f} rescued {np.mean([a[1] for a in v]):.2f} invalid {np.mean([a[2] for a in v]):.2f}" for k,v in A.items()),ex.most_common(5))
D=load("164956"); print({t:sorted({x["true_label"] for x in D if x["dataset_type"]==t}) for t in {x["dataset_type"] for x in D}})
