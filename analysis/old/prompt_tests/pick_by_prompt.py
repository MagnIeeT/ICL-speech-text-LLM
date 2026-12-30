# Which strategy for which prompt, and can we pick it without correct answers (or with a few)? No new inference.
# Situations: correct names with all / half / no definitions, wrong names with all definitions, meaningless names (label1..N, symbols) with all definitions.
from missing_definition import *
ST=("IT","Sym","Flip"); BB=("qwen","af3"); rng=np.random.default_rng(0)
SIT={"names right, all defs":lambda bb,st,s,t:view(bb,st,s,"right","both",t),"names right, half defs":lambda bb,st,s,t:MD[bb,st,s,"both",t],
"names right, no defs":lambda bb,st,s,t:view(bb,st,s,"right","name",t),"names wrong, all defs":lambda bb,st,s,t:view(bb,st,s,"wrong","both",t),
"label1..N, all defs":lambda bb,st,s,t:view(bb,st,s,"right","gen",t),"symbols, all defs":lambda bb,st,s,t:view(bb,st,s,"right","sym",t)}
OK={(bb,k,st,t):np.stack([f(bb,st,s,t)==G[t] for s in SDS]) for bb in BB for k,f in SIT.items() for st in ST for t in TASKS}      # seeds x clips
acc=lambda bb,k,st:np.array([[100*OK[bb,k,st,t][i].mean() for t in TASKS] for i in range(3)])      # seeds x tasks
ms=lambda a:f"{np.mean(a):5.1f} ± {np.std(a,ddof=1):3.1f}"
def boot(bb,k,a,b,B=1000):
    o=[]
    for _ in range(B):
        s=rng.integers(0,3,3); d=[]
        for t in TASKS: j=rng.integers(0,len(G[t]),len(G[t])); d.append(OK[bb,k,a,t][s][:,j].mean()-OK[bb,k,b,t][s][:,j].mean())
        o.append(100*np.mean(d))
    return "[%.1f, %.1f]"%tuple(np.percentile(o,[2.5,97.5]))

print("1. accuracy of each strategy in each situation, mean of four tasks ± std over seeds")
for bb in BB:
    for k in SIT:
        d={st:acc(bb,k,st).mean(1) for st in ST}
        print(f"  {bb:4} {k:24}"+"  ".join(f"{st} {ms(d[st])}" for st in ST)+f" | Sym-IT {np.mean(d['Sym']-d['IT']):+.1f} {boot(bb,k,'Sym','IT')}  Flip-IT {np.mean(d['Flip']-d['IT']):+.1f} {boot(bb,k,'Flip','IT')}  Sym-Flip {np.mean(d['Sym']-d['Flip']):+.1f} {boot(bb,k,'Sym','Flip')}")
print("\n   meaningless names, share of answers that are a listed name | accuracy when only listed names count")
for bb in BB:
    for n in("gen","sym"):
        o=[]
        for st in ST:
            L,A=[],[]
            for s in SDS:
                for t in TASKS:
                    e=[P[(bb,st,s)][n].get(x) for x in BT[t]]; l=np.array([bool(q) and q[0].startswith("listed") for q in e]); c=np.array([bool(q) and q[1]==GOLD[x] for q,x in zip(e,BT[t])]); L.append(l.mean()); A.append((l&c).mean())
            o.append(f"{st} listed {100*np.mean(L):3.0f} acc {100*np.mean(A):4.1f}")
        print(f"  {bb:4} {n:4} "+"  ".join(o))

print("\n2. label-free check: do names and definitions agree on this task? share of clips with the same answer, all definitions present")
CHK={"IT normal vs Sym label1..N":lambda bb,s,w,t:(view(bb,"IT",s,w,"both",t),view(bb,"Sym",s,"right","gen",t)),
"IT normal vs IT label1..N (one model)":lambda bb,s,w,t:(view(bb,"IT",s,w,"both",t),view(bb,"IT",s,"right","gen",t)),
"IT names only vs Sym label1..N":lambda bb,s,w,t:(view(bb,"IT",s,w,"name",t),view(bb,"Sym",s,"right","gen",t))}
GRP={"ravdess_song":0,"skit_s2i":1,"minds14_fr":2,"minds14_ko":2}      # French and Korean share labels: hold them out together
for nm,f in CHK.items():
    AG={}
    for bb in BB:
        for w in("right","wrong"):
            for t in TASKS:
                for s in SDS: x,y=f(bb,s,w,t); AG[bb,w,t,s]=((x==y)&(x>=0))
    print(" ",nm)
    for bb in BB: print(f"    {bb:4} "+"  ".join(f"{t[:4]+t[-2:]} right {100*np.mean([AG[bb,'right',t,s].mean() for s in SDS]):3.0f} wrong {100*np.mean([AG[bb,'wrong',t,s].mean() for s in SDS]):3.0f}" for t in TASKS)+f" | lowest right {100*min(AG[bb,'right',t,s].mean() for t in TASKS for s in SDS):.0f}, highest wrong {100*max(AG[bb,'wrong',t,s].mean() for t in TASKS for s in SDS):.0f}")
    # threshold from the other task groups (halfway between mean right and mean wrong), decision on the held-out task from n unlabelled clips
    for n in(10,20,50,None):
        o=[]
        for bb in BB:
            h=[]
            for t in TASKS:
                O=[u for u in TASKS if GRP[u]!=GRP[t]]; th=np.mean([AG[bb,w,u,s].mean() for w in("right","wrong") for u in O for s in SDS])
                for s in SDS:
                    for w in("right","wrong"):
                        a=AG[bb,w,t,s]; r=[a.mean()] if n is None else [a[rng.choice(len(a),n,replace=False)].mean() for _ in range(300)]
                        h.append(np.mean([(v>=th)==(w=="right") for v in r]))
            o.append(f"{bb} {100*np.mean(h):.1f}%")
        print(f"      correct decision with {'all' if n is None else n} unlabelled clips: "+", ".join(o))
    if nm.startswith("IT normal vs Sym"): MAIN=AG

print("\n3. rule: any definition missing -> IT; names known to be meaningless -> Sym; else agreement check (all clips): high -> IT, low -> Flip. mean of four tasks")
print("   the strategy per situation is also re-chosen on the OTHER task groups ('held out'), so it is not picked on the task it is scored on")
for bb in BB:
    tot={st:[] for st in ST+("rule","held out","best single per task")}
    for k in SIT:
        r=np.zeros((3,4)); h=np.zeros((3,4)); b=np.zeros((3,4))
        for ti,t in enumerate(TASKS):
            O=[u for u in TASKS if GRP[u]!=GRP[t]]; th=np.mean([MAIN[bb,w,u,s].mean() for w in("right","wrong") for u in O for s in SDS]); pick=max(ST,key=lambda st:np.mean([OK[bb,k,st,u].mean() for u in O]))
            for i,s in enumerate(SDS):
                if "half" in k or "no defs" in k: c="IT"
                elif "label1" in k or "symbols" in k: c="Sym"
                else: c="IT" if MAIN[bb,"wrong" if "wrong" in k else "right",t,s].mean()>=th else "Flip"
                r[i,ti]=100*OK[bb,k,c,t][i].mean(); h[i,ti]=100*OK[bb,k,pick,t][i].mean(); b[i,ti]=max(100*OK[bb,k,st,t].mean() for st in ST)
        for st in ST: tot[st].append(acc(bb,k,st).mean(1))
        tot["rule"].append(r.mean(1)); tot["held out"].append(h.mean(1)); tot["best single per task"].append(b.mean(1))
        print(f"  {bb:4} {k:24}"+"  ".join(f"{n} {ms(v[-1])}" for n,v in tot.items()))
    print(f"  {bb:4} {'WORST situation':24}"+"  ".join(f"{n} {min(x.mean() for x in v):5.1f}      " for n,v in tot.items()))
    print(f"  {bb:4} {'mean of situations':24}"+"  ".join(f"{n} {np.mean([x.mean() for x in v]):5.1f}      " for n,v in tot.items()))

print("\n4. n labelled clips from the new task: take the strategy that is right most often on them (ties: IT), score on the remaining clips; 300 draws")
for bb in BB:
    for k in SIT:
        o=[]
        for n in(5,10,20,50):
            v=[]
            for t in TASKS:
                N_=len(G[t])
                for i in range(3):
                    A=np.stack([OK[bb,k,st,t][i] for st in ST]).astype(float)
                    for _ in range(300): j=rng.choice(N_,n,replace=False); c=int(np.argmax(A[:,j].sum(1)-1e-3*np.arange(3))); v.append((A[c].sum()-A[c,j].sum())/(N_-n))
            o.append(f"n={n} {100*np.mean(v):.1f}")
        print(f"  {bb:4} {k:24}"+"  ".join(o)+"   | always "+", ".join(f"{st} {acc(bb,k,st).mean():.1f}" for st in ST))

print("\n5. two models only, no Flip: any definition missing -> IT, normal prompt; names meaningless -> Sym; else check IT normal prompt against Sym label1..N on n unlabelled clips: agree -> IT, else hide the names and use Sym label1..N")
def two(bb,k,s,t,n,R=200):
    """expected per-clip correctness; the threshold comes from the other task groups, the n check clips are drawn at random"""
    i=SDS.index(s)
    if "half" in k or "no defs" in k: return OK[bb,k,"IT",t][i].astype(float)
    if "label1" in k or "symbols" in k: return OK[bb,k,"Sym",t][i].astype(float)
    w="wrong" if "wrong" in k else "right"; O=[u for u in TASKS if GRP[u]!=GRP[t]]; th=np.mean([MAIN[bb,q,u,z].mean() for q in("right","wrong") for u in O for z in SDS]); a=MAIN[bb,w,t,s]
    p=float(a.mean()>=th) if n is None else np.mean([a[rng.choice(len(a),n,replace=False)].mean()>=th for _ in range(R)])
    return p*OK[bb,k,"IT",t][i]+(1-p)*OK[bb,"label1..N, all defs","Sym",t][i]
for bb in BB:
    for n in(20,50,None):
        W=[]
        for k in SIT:
            D={t:np.stack([two(bb,k,s,t,n) for s in SDS]) for t in TASKS}; v=[100*np.mean([D[t][i].mean() for t in TASKS]) for i in range(3)]; W.append(np.mean(v)); o=[]
            for st in ST:
                B=[]
                for _ in range(500):
                    z=rng.integers(0,3,3); d=[]
                    for t in TASKS: j=rng.integers(0,len(G[t]),len(G[t])); d.append(D[t][z][:,j].mean()-OK[bb,k,st,t][z][:,j].mean())
                    B.append(100*np.mean(d))
                o.append(f"minus {st} {np.mean(v)-acc(bb,k,st).mean():+5.1f} [{np.percentile(B,2.5):.1f}, {np.percentile(B,97.5):.1f}]")
            if n==50: print(f"  {bb:4} {k:24} {ms(v)}  per task {' '.join('%.0f'%(100*D[t].mean()) for t in TASKS)}  "+"  ".join(o))
        print(f"  {bb:4} n={'all' if n is None else n}: worst situation {min(W):.1f}, mean of situations {np.mean(W):.1f}")
