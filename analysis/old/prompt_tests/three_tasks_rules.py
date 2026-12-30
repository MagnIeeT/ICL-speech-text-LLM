# User's rule on Skit, French, Korean (correct names, full definitions): two strategies agree -> take it, else Sym (or Flip). Mean of 3 tasks minus IT, 95% range.
from clue_views import *
rng=np.random.default_rng(0); T3=TASKS[1:]
def mvote(L,K): A=np.stack(L); return np.where((A>=0).any(0),mv(A,K).argmax(0),-1)
for bb in("qwen","af3"):
    R={}
    for t in T3:
        K=len(LAB[t])
        for s in SDS:
            g=lambda st,v="both":view(bb,st,s,"right",v,t); i,y,f=g("IT"),g("Sym"),g("Flip"); s3=mvote([y,g("Sym","sym"),g("Sym","gen")],K); a=(i==f)&(i>=0); b=(i==y)&(i>=0)
            for k,p in {"IT alone":i,"Sym alone":y,"Flip alone":f,"Sym 3 prompts":s3,"IT=Flip, else Sym":np.where(a,i,y),"IT=Flip, else Sym 3 prompts":np.where(a,i,s3),"IT=Sym, else Sym":np.where(b,i,y),"IT=Sym, else Flip":np.where(b,i,f)}.items(): R.setdefault(k,{}).setdefault(t,[]).append(p==G[t])
    R={k:{t:np.stack(v).astype(float) for t,v in d.items()} for k,d in R.items()}
    def rng_(k,o):
        D=[]
        for _ in range(1000):
            s=rng.integers(0,3,3); D.append(100*np.mean([(lambda ix:(R[k][t][s][:,ix]-R[o][t][s][:,ix]).mean())(rng.integers(0,len(BT[t]),len(BT[t]))) for t in T3]))
        return "%+.1f [%.1f, %.1f]"%(100*np.mean([(R[k][t]-R[o][t]).mean() for t in T3]),*np.percentile(D,[2.5,97.5]))
    print(f"\n{bb}: Skit / French / Korean / mean | minus IT | minus Flip | seeds above IT")
    for k in R: print(f"  {k:28}"," / ".join(f"{100*R[k][t].mean():.1f}" for t in T3),f"/ {np.mean([100*R[k][t].mean() for t in T3]):.1f} | {rng_(k,'IT alone')} | {rng_(k,'Flip alone')} | {sum(np.mean([R[k][t][s].mean()-R['IT alone'][t][s].mean() for t in T3])>0 for s in range(3))}/3")
# is name-following on emotion due to CREMA-D? wrong-name test per class: names also in CREMA-D (neutral, happy, sad, angry) vs not (calm, fearful)
print("\nRAVDESS wrong-name test, follows name %, by the correct class (n clips)")
gold=np.array([LAB["ravdess_song"][i] for i in G["ravdess_song"]]); print("  n",{c:int((gold==c).sum()) for c in LAB["ravdess_song"]})
for bb in("qwen","af3"):
    for st in("base","IT","Sym","Flip"):
        a=np.stack([X[(bb,st,s,"ravdess_song")][4] for s in sd(st)]).mean(0); print(f"  {bb:5}{st:5}",{c:round(a[gold==c].mean()) for c in LAB["ravdess_song"]})
