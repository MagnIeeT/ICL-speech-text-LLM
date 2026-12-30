# Missing-definition runs (md_*): the correct class and others (half of all classes) have a name but no definition. Same missing set per clip for every model.
from clue_views import *
import os
MD={}; bbs={"qwen":"qa","af3":"af"}
for bb,a in bbs.items():
    for st in("IT","Sym","Flip"):
        for s in SDS:
            run=f"2026-12-29/md_{a}_{st}_s{s}"
            if not (os.path.exists(T0+"md_done/"+run.split("/")[1]) and glob.glob(M+run+"/*_p.json")): continue
            for v,mode in(("both","original"),("sym","fixed"),("gen","fixed_generic_shuf1")):
                if v!="both" and st!="Sym": continue
                D=rows(run,mode)
                for t in TASKS:
                    ix={c:i for i,c in enumerate(LAB[t])}; sh=shown({"both":"real"}.get(v,v),t); o=[]
                    for x in BT[t]:
                        if x not in D: o.append(-1); continue
                        k,c=parse(D[x]["raw_prediction"],t,sh); c=c if k.startswith("listed") or v=="both" else (rescue(D[x]["raw_prediction"],sh) if k=="other" else c); o.append(ix.get(c,-1))
                    MD[bb,st,s,v,t]=np.array(o)
if __name__=="__main__":
    ms=lambda a:f"{np.mean(a):.0f} ± {np.std(a,ddof=1):.0f}" if len(a)>1 else f"{np.mean(a):.0f} (1 seed)"
    print("accuracy, correct names: FULL definitions -> MISSING definitions | emotion, Skit, French, Korean, mean")
    for bb in bbs:
        for st in("IT","Sym","Flip"):
            for v in("both","sym","gen"):
                S=[s for s in SDS if (bb,st,s,v,"skit_s2i") in MD]
                if not S: continue
                f=np.array([[100*(view(bb,st,s,"right",v,t)==G[t]).mean() for t in TASKS] for s in S]); m=np.array([[100*(MD[bb,st,s,v,t]==G[t]).mean() for t in TASKS] for s in S])
                print(f"{bb:5}{st:5}{v:5} seeds {S}","  ".join(f"{f[:,i].mean():.0f} -> {ms(m[:,i])}" for i in range(4)),f"| {f.mean():.1f} -> {m.mean():.1f} | drop per seed {np.round((m-f).mean(1),1)}")
