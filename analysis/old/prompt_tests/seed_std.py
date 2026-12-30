# mean and standard deviation over the 3 seeds: (1) each strategy with one clue only, (2) methods against IT, paired by seed. Correct names, four tasks.
from clue_views import *
def mvote(L,K): A=np.stack(L); return np.where((A>=0).any(0),mv(A,K).argmax(0),-1)
ms=lambda a:f"{np.mean(a):.1f} ± {np.std(a,ddof=1):.1f}"
for bb in("qwen","af3"):
    g=lambda st,s,v,t,w="right":view(bb,st,s,w,v,t); acc=lambda st,v,w="right":np.array([[100*(g(st,s,v,t,w)==G[t]).mean() for t in TASKS] for s in SDS])   # seeds x tasks
    print(f"\n== {bb}: one clue only, emotion | Skit | French | Korean | mean of 4 (std over seeds)")
    for v,n in(("name","names only"),("gen","definitions only, label1..N"),("sym","definitions only, symbols"),("both","normal prompt")):
        for st in("IT","Sym","Flip"):
            a=acc(st,v); print(f"  {n:28}{st:5}"," | ".join(ms(a[:,i]) for i in range(4)),"|",ms(a.mean(1)))
        d=(acc("Sym",v)-acc("IT",v)); print(f"  {'':28}Sym-IT per seed, mean of 4:",np.round(d.mean(1),1),ms(d.mean(1)))
    d=(acc("Sym","both","wrong")-acc("IT","both","wrong")).mean(1); print("  trust: follows definition in the wrong-name test, Sym-IT",np.round(d,1),ms(d))
    M={}
    for t in TASKS:
        K=len(LAB[t])
        for s in SDS:
            i,y,f,a,b=g("IT",s,"both",t),g("Sym",s,"both",t),g("Flip",s,"both",t),g("Sym",s,"sym",t),g("Sym",s,"gen",t); s3=mvote([y,a,b],K)
            for k,p in {"IT":i,"Sym":y,"Flip":f,"Sym 3 prompts":s3,"IT=Flip, else Sym 3 prompts":np.where((i==f)&(i>=0),i,s3),"switch (Sym stable, else IT)":np.where((a==b)&(a>=0),a,i)}.items(): M.setdefault(k,np.zeros((3,4)))[s-1,TASKS.index(t)]=100*(p==G[t]).mean()
    print(f"-- {bb}: methods, mean ± std | minus IT per seed (mean of 4) | mean ± std | 95% range from seeds alone (t, 2 df)")
    for k,a in M.items():
        d=(a-M["IT"]).mean(1); h=4.303*d.std(ddof=1)/3**.5; print(f"  {k:30}"," | ".join(ms(a[:,i]) for i in range(4)),"|",ms(a.mean(1)),"||",np.round(d,1),ms(d),f"[{d.mean()-h:.1f}, {d.mean()+h:.1f}]")
