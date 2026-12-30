# Correct names. Does a model do better with BOTH clues than with its best single clue? gain = normal prompt minus best of (names only, symbols, label1..N), best chosen per task from the seed mean.
from clue_views import *
rng=np.random.default_rng(0); SV=("name","sym","gen")
for bb in("qwen","af3"):
    C={(st,v,t):np.stack([view(bb,st,s,"right",v,t)==G[t] for s in SDS]).astype(float) for st in("IT","Sym","Flip") for v in SV+("both",) for t in TASKS}; Q={}
    for st in("IT","Sym","Flip"):
        o=[]; d=[]
        for t in TASKS:
            b=max(SV,key=lambda v:C[st,v,t].mean()); x=100*(C[st,"both",t]-C[st,b,t]); Q[st,t]=x; d.append(x.mean(1)); o.append(f"{t[:4]+t[-2:]} {x.mean():+.1f} (best single: {b}) seeds {np.round(x.mean(1),1)}")
        d=np.mean(d,0); print(f"{bb:5}{st:5}","  ".join(o),f"| mean of 4 {d.mean():+.1f} ± {d.std(ddof=1):.1f}")
        y=np.mean([[100*(C[st,"both",t][s].mean()-C[st,"name",t][s].mean()) for t in TASKS] for s in range(3)],1); z=np.mean([[100*(C[st,"both",t][s].mean()-(C[st,"sym",t][s].mean()+C[st,"gen",t][s].mean())/2) for t in TASKS] for s in range(3)],1)
        print(f"          adding definitions to names {y.mean():+.1f} ± {y.std(ddof=1):.1f} | adding real names to definitions (average of the two meaningless namings) {z.mean():+.1f} ± {z.std(ddof=1):.1f}")
    for a in("Sym","Flip"):
        D=[]
        for _ in range(1000):
            s,r=rng.integers(0,3,3),rng.integers(0,3,3); D.append(np.mean([(lambda i:Q["IT",t][s][:,i].mean()-Q[a,t][r][:,i].mean())(rng.integers(0,len(BT[t]),len(BT[t]))) for t in TASKS]))
        print(f"      gain IT minus {a}: {np.mean([Q['IT',t].mean()-Q[a,t].mean() for t in TASKS]):+.1f} [{np.percentile(D,2.5):.1f}, {np.percentile(D,97.5):.1f}]; without emotion {np.mean([Q['IT',t].mean()-Q[a,t].mean() for t in TASKS[1:]]):+.1f}")
