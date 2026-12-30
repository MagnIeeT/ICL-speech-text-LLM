# Real names: macro F1 per task with the old strict scoring, then with parse() and duplicate audio removed. Also lists answers that differ from the listed spelling.
from clue_views import *
from collections import Counter
print("clips per task: rows / unique audio:",{t:(len(IDS[t]),len({x['audio'] for x in IDS[t]})) for t in TASKS})
def f1(p,g,n):
    o=[]
    for c in range(n):
        tp=((p==c)&(g==c)).sum(); d=(p==c).sum()+(g==c).sum(); o.append(2*tp/d if d else 0)
    return np.mean(o)
def strict(bb,st,s,nm,t,dedup):
    r=ck(bb,st,s)[nm]; D=rows(r[0],r[1]); ix={c:i for i,c in enumerate(LAB[t])}
    K=[k for k in D if k[0]==t and (not dedup or k in KEEP)]
    p=np.array([ix.get((D[k]["predicted_label"] or "").strip().lower(),-1) for k in K]); g=np.array([ix[GOLD[k].lower()] for k in K])
    return f1(p,g,len(ix))
for bb in("qwen","af3"):
    print(f"\n{bb}: macro F1, real names, 3-seed mean | emotion Skit French Korean | mean")
    R={}
    for st in("IT","Sym","Flip"):
        for lab,fn in(("old scoring",lambda s,t:strict(bb,st,s,"real",t,False)),("fixed scoring, no duplicates",lambda s,t:f1(view(bb,st,s,"right","both",t),G[t],len(LAB[t])))):
            m=np.array([[fn(s,t) for t in TASKS] for s in SDS]); R[st,lab]=m
            print(f"  {st:5}{lab:30}"," ".join(f"{x:.3f}" for x in m.mean(0)),f"| {m.mean():.3f}")
    for lab in("old scoring","fixed scoring, no duplicates"): d=(R["IT",lab]-R["Sym",lab]).mean(1); print(f"  IT - Sym, {lab}: {d.mean():+.3f}, seeds {np.round(d,3)}")
c=Counter()
for s in SDS:
    r=ck("qwen","Sym",s)["real"]; D=rows(r[0],r[1]); L=set(LAB["minds14_fr"])
    for k,x in D.items():
        a=(x["raw_prediction"] or "").strip()
        if k[0]=="minds14_fr" and a.lower() not in L: c[(s,a[:25])]+=1
print("\nQwen Sym, French, answers not spelled exactly as listed:",c.most_common(6))
