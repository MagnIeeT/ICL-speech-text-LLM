# User's rule: IT (names) and Flip (definitions) agree -> take it; otherwise vote among Sym, IT, Flip. No new inference. Same seed for the three models: on Qwen this gives them the same swapped names. On AF3 every run used other swaps, so its names-wrong rows mix prompts.
from clue_views import *
import sys
BB=[sys.argv[1]] if len(sys.argv)>1 else ["qwen","af3"]; ROT=[(1,1,1),(2,2,2),(3,3,3)]; rng=np.random.default_rng(0)
g=lambda bb,st,s,w,v,t:view(bb,st,s,w,v,t)
def sym3(bb,s,w,t): A=np.stack([g(bb,"Sym",s,w,v,t) for v in("both","sym","gen")]); return np.where((A>=0).any(0),mv(A,len(LAB[t])).argmax(0),-1)
def rest_vote(first,others,K):   # ties: first member of `others` wins
    A=np.stack(others); return np.where((A>=0).any(0),mv(A,K).argmax(0),-1)
PAIR={"IT normal + Flip normal":("both","both"),"IT names only + Flip symbols":("name","sym"),"IT names only + Flip label1..N":("name","gen"),"IT normal + Flip symbols":("both","sym")}
for bb in BB:
    print("\n==",bb,"| agreement: share of clips where the two agree, and how often that shared answer is right")
    for k,(a,b) in PAIR.items():
        for w in("right","wrong"):
            o=[]
            for t in TASKS:
                q=[]
                for i,_,f in ROT:
                    x,y=g(bb,"IT",i,w,a,t),g(bb,"Flip",f,w,b,t); m=(x==y)&(x>=0); q.append((m.mean(),(x==G[t])[m].mean() if m.any() else np.nan))
                o.append(np.nanmean(q,0)*100)
            print(f"  {k:32} names {w:5} "+"  ".join(f"{t[:4]+t[-2:]} agree {v[0]:3.0f} right {v[1]:3.0f}" for t,v in zip(TASKS,o))+f"  | mean agree {np.mean([v[0] for v in o]):.0f} right {np.nanmean([v[1] for v in o]):.0f}")
    R={}
    def add(nm,f): R[nm]={(w,t):np.stack([f(i,s,fl,w,t)==G[t] for i,s,fl in ROT]).astype(float) for w in("right","wrong") for t in TASKS}
    add("IT normal prompt",lambda i,s,f,w,t:g(bb,"IT",i,w,"both",t)); add("Sym normal prompt",lambda i,s,f,w,t:g(bb,"Sym",s,w,"both",t)); add("Flip normal prompt",lambda i,s,f,w,t:g(bb,"Flip",f,w,"both",t)); add("Sym 3 prompts, vote",lambda i,s,f,w,t:sym3(bb,s,w,t))
    for k,(a,b) in PAIR.items():
        def rule(kind,a=a,b=b):
            def h(i,s,f,w,t):
                x,y=g(bb,"IT",i,w,a,t),g(bb,"Flip",f,w,b,t); m=(x==y)&(x>=0); z=g(bb,"Sym",s,w,"both",t) if kind!="sym3" else sym3(bb,s,w,t)
                r=z if kind in("sym","sym3") else rest_vote(None,[z,y,x],len(LAB[t])); return np.where(m,x,r)
            return h
        add(f"{k}, rest: vote Sym/Flip/IT",rule("vote")); add(f"{k}, rest: Sym 3 prompts",rule("sym3"))
    print(f"  {'names right / wrong':60}"+"".join(f"{t[:4]+t[-2:]:>12}" for t in TASKS)+"   mean of 4      right minus IT [95% CI]")
    for k,r in R.items():
        v={w:[100*r[w,t].mean() for t in TASKS] for w in("right","wrong")}; B=[]
        for _ in range(600):
            ix={t:rng.integers(0,len(BT[t]),len(BT[t])) for t in TASKS}; s=rng.integers(0,3,3); B.append(100*np.mean([r["right",t][s][:,ix[t]].mean()-R["IT normal prompt"]["right",t][s][:,ix[t]].mean() for t in TASKS]))
        print(f"  {k:60}"+"".join(f"{a:7.0f} /{b:3.0f}" for a,b in zip(v["right"],v["wrong"]))+f"   {np.mean(v['right']):.1f} / {np.mean(v['wrong']):.1f}   {np.mean(v['right'])-100*np.mean([R['IT normal prompt']['right',t].mean() for t in TASKS]):+.1f} [{np.percentile(B,2.5):.1f}, {np.percentile(B,97.5):.1f}]")
