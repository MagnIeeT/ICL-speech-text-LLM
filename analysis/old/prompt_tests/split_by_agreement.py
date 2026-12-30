# Correct names, full definitions, four tasks. (1) each method per task, minus IT with 95% range; (2) clips split by IT = Flip: accuracy of each strategy in each part.
from clue_views import *
import sys
BB=[sys.argv[1]] if len(sys.argv)>1 else ["qwen","af3"]; rng=np.random.default_rng(0); w="right"
def mvote(L,K): A=np.stack(L); return np.where((A>=0).any(0),mv(A,K).argmax(0),-1)
for bb in BB:
    R={}
    for t in TASKS:
        K=len(LAB[t]); g=lambda st,s,v="both":view(bb,st,s,w,v,t); q={}
        for s in SDS:
            i,y,f=g("IT",s),g("Sym",s),g("Flip",s); s3=mvote([y,g("Sym",s,"sym"),g("Sym",s,"gen")],K); s4=mvote([y,g("Sym",s,"sym"),g("Sym",s,"gen"),g("Sym",s,"name")],K); m=(i==f)&(i>=0)
            for k,p in {"IT":i,"Sym":y,"Flip":f,"A 3 prompts":s3,"A 4 prompts":s4,"B agree, else Sym x3":np.where(m,i,s3),"B agree, else Sym":np.where(m,i,y)}.items(): q.setdefault(k,[]).append(p==G[t])
            q.setdefault("agree",[]).append(m)
        R[t]={k:np.stack(v) for k,v in q.items()}
    print(f"\n== {bb}: accuracy per task, (difference to IT [95% range over clips and seeds]; seeds better than IT)")
    for k in("IT","Sym","Flip","A 3 prompts","A 4 prompts","B agree, else Sym","B agree, else Sym x3"):
        o=[]
        for t in TASKS:
            a,b=R[t][k].astype(float),R[t]["IT"].astype(float); D=[]
            for _ in range(1000):
                ix=rng.integers(0,a.shape[1],a.shape[1]); s1=rng.integers(0,3,3); D.append(100*(a[s1][:,ix]-b[s1][:,ix]).mean())
            o.append(f"{t[:4]+t[-2:]} {100*a.mean():.1f}"+("" if k=="IT" else f" ({100*(a-b).mean():+.1f} [{np.percentile(D,2.5):.0f},{np.percentile(D,97.5):.0f}]; {(a.mean(1)>b.mean(1)).sum()}/3)"))
        print(f"  {k:21}","  ".join(o),f" | mean {np.mean([100*R[t][k].mean() for t in TASKS]):.1f}")
    print(f"-- {bb}: split. share of clips | accuracy IT / Sym / Flip / Sym x3")
    for nm,neg in(("IT and Flip AGREE",0),("they DISAGREE",1)):
        o=[]; z=[]
        for t in TASKS:
            m=R[t]["agree"]^bool(neg); v=[100*R[t][k][m].mean() for k in("IT","Sym","Flip","A 3 prompts")]; z.append([100*m.mean()]+v)
            sd=" ".join("/".join("%.0f"%(100*R[t][k][s][m[s]].mean()) for k in("IT","Sym","Flip")) for s in range(3))
            o.append(f"{t[:4]+t[-2:]} {100*m.mean():.0f}% (n~{m.sum()//3}) | "+" / ".join(f"{x:.0f}" for x in v)+f" [seeds {sd}]")
        print(f"  {nm:18}","\n                     ".join(o)); print("                     mean of tasks: share %.0f | %.0f / %.0f / %.0f / %.0f"%tuple(np.mean(z,0)))
    print("  disagree: either IT or Flip right %",{t[:4]+t[-2:]:round(100*(R[t]["IT"]|R[t]["Flip"])[~R[t]["agree"]].mean()) for t in TASKS}," IT, Flip or Sym right %",{t[:4]+t[-2:]:round(100*(R[t]["IT"]|R[t]["Flip"]|R[t]["Sym"])[~R[t]["agree"]].mean()) for t in TASKS})
