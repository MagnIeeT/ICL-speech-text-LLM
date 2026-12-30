# Do the methods hold in all realistic cases? correct names + full definitions, correct names + missing definitions, meaningless names (label1..N) + full definitions
from missing_definition import *
def mvote(L,K): A=np.stack(L); return np.where((A>=0).any(0),mv(A,K).argmax(0),-1)
ms=lambda a:f"{np.mean(a):.1f} ± {np.std(a,ddof=1):.1f}"
for bb in bbs:
    need=[(bb,st,s,v,"skit_s2i") for s in SDS for st,v in(("IT","both"),("Flip","both"),("Sym","both"),("Sym","sym"),("Sym","gen"))]
    if any(k not in MD for k in need): print(bb,"not complete, missing",[k[1:4] for k in need if k not in MD]); continue
    R={}; print(f"\n== {bb}")
    for c in("full","missing"):
        g=lambda st,s,v,t:view(bb,st,s,"right",v,t) if (c=="full" or v=="name") else MD[bb,st,s,v,t]
        for ti,t in enumerate(TASKS):
            K=len(LAB[t])
            for s in SDS:
                i,y,f,a,b,nI,nS=g("IT",s,"both",t),g("Sym",s,"both",t),g("Flip",s,"both",t),g("Sym",s,"sym",t),g("Sym",s,"gen",t),g("IT",s,"name",t),g("Sym",s,"name",t); s3=mvote([y,a,b],K); st_=(a==b)&(a>=0); e=(i==f)&(i>=0); e2=(i==y)&(i>=0)
                for k,p in {"IT":i,"Sym":y,"Flip":f,"names only, IT":nI,"Sym 3 prompts":s3,"Sym 4 prompts (+names only)":mvote([y,a,b,nS],K),"switch: Sym stable, else IT":np.where(st_,a,i),"IT=Flip, else Sym 3 prompts":np.where(e,i,s3),"IT=Flip, else Sym":np.where(e,i,y),"IT=Flip, else IT names only":np.where(e,i,nI),"vote IT, Sym, Flip":mvote([y,i,f],K),"vote IT, Sym, IT names only":mvote([i,y,nI],K)}.items(): R.setdefault((c,k),np.zeros((3,4)))[s-1,ti]=100*(p==G[t]).mean()
                R.setdefault((c,"_stable"),np.zeros((3,4)))[s-1,ti]=100*st_.mean(); R.setdefault((c,"_stable right"),np.zeros((3,4)))[s-1,ti]=100*(a==G[t])[st_].mean(); R.setdefault((c,"_IT=Flip"),np.zeros((3,4)))[s-1,ti]=100*e.mean(); R.setdefault((c,"_IT=Flip right"),np.zeros((3,4)))[s-1,ti]=100*(i==G[t])[e].mean(); R.setdefault((c,"_IT=Sym"),np.zeros((3,4)))[s-1,ti]=100*e2.mean(); R.setdefault((c,"_IT=Sym right"),np.zeros((3,4)))[s-1,ti]=100*(i==G[t])[e2].mean()
    for (c,k) in list(R):
        if c!="full": continue
        F,Q=R["full",k],R["missing",k]; x=lambda A:" ".join(f"{v:3.0f}" for v in A.mean(0))
        print(f"  {k:30} full {x(F)} | {ms(F.mean(1))}   missing {x(Q)} | {ms(Q.mean(1))}"+("" if k[0]=="_" else f"   minus IT: full {ms((F-R['full','IT']).mean(1))}, missing {ms((Q-R['missing','IT']).mean(1))}"))
# signals for whatever is ready: does Sym give the same (wrong) answer twice when definitions are missing?
for bb in bbs:
    S=[s for s in SDS if (bb,"Sym",s,"gen","skit_s2i") in MD]
    for t in TASKS:
        if S: v=[(MD[bb,"Sym",s,"sym",t],MD[bb,"Sym",s,"gen",t]) for s in S]; print(bb,t,"missing definitions: Sym stable %.0f%%, right when stable %.0f%%"%(100*np.mean([((a==b)&(a>=0)).mean() for a,b in v]),100*np.mean([(a==G[t])[(a==b)&(a>=0)].mean() for a,b in v])))
