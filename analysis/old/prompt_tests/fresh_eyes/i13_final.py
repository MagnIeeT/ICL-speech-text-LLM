from i10_position_cells import *
def F(k,x): return (D[k+("flip",)].get(x) or {}).get("name")
print("1a. placebo: slope of P(neutral-naming answer = class on the line that will carry the gold name) on that line's position, class FE")
for st in("IT","Sym"):
    for bb in("qwen","af3"):
        R=cells(bb,st,INT)
        for r in R:
            p=perm(bb,st,r["s"],r["t"]); inv={b:a for a,b in p.items()}; X=[x for x in CL[r["t"]] if GOLD[x]==r["c"]]
            for n in("sym","gen"): r["pl_"+n]=np.mean([cls((bb,st,r["s"],n),x)==inv[r["c"]] for x in X])
        print("  ",bb,st,"conflict N-rate slope %+.2f p=%.3f"%within(R,"n","i")[:2],"| placebo sym %+.3f p=%.2f"%within(R,"pl_sym","i")[:2],"| placebo gen %+.3f p=%.2f"%within(R,"pl_gen","i")[:2])
print("1b. raw slope of name share on (name line - definition line), per run, intents; base included")
for bb in("qwen","af3"):
    for st in ST:
        o=[]
        for s in sd(st):
            R=[r for r in cells(bb,st,INT) if r["s"]==s]; x=np.array([r["dist"] for r in R]); y=np.array([r["y"] for r in R]); o.append("%+.2f (r %+.2f, n%d)"%(np.polyfit(x,y,1)[0],np.corrcoef(x,y)[0,1],len(R)) if y.std()>0 else "nan")
        print("  ",bb,st," ".join(o))
print("1c. pooled clips, intents: name share by where gold name line sits relative to gold definition line (>=5 below / >=5 above)")
for bb in("qwen","af3"):
    for st in("base","IT","Sym","Flip"):
        R=cells(bb,st,INT); a=[r["y"] for r in R if r["dist"]>=5/13-1e-9]; b=[r["y"] for r in R if r["dist"]<=-5/13+1e-9]; print("  ",bb,st,f"below {np.mean(a):.2f} (n{len(a)}) above {np.mean(b):.2f} (n{len(b)})")
print("2. name share N/(N+D), task-averaged over intents and emotion; bootstrap over class cells + seeds")
rng=np.random.default_rng(0)
def sh(bb,st,T,boot=0):
    C_={}
    for s in sd(st):
        for t in T:
            k=(bb,st,s); p=perm(*k,t)
            C_[(s,t)]=np.array([[sum(F(k,x)==c for x in CL[t] if GOLD[x]==c),sum(F(k,x)==p[c] for x in CL[t] if GOLD[x]==c)] for c in LAB[t]])
    f=lambda S,ix:np.mean([np.sum([C_[(s,t)][ix[(s,t)]][:,0].sum() for s in S])/max(1,np.sum([C_[(s,t)][ix[(s,t)]].sum() for s in S])) for t in T])
    full={k:np.arange(len(v)) for k,v in C_.items()}; o=[f(rng.choice(sd(st),len(sd(st))),{k:rng.integers(0,len(v),len(v)) for k,v in C_.items()}) for _ in range(boot)]
    return f(sd(st),full),np.array(o),[f((s,),full) for s in sd(st)]
for T,l in((INT,"intents"),(["ravdess_song"],"emotion")):
    for bb in("qwen","af3"):
        r={st:sh(bb,st,T,500) for st in ST}
        print("  ",l,bb," ".join(f"{st} {v[0]:.2f} [{np.percentile(v[1],2.5):.2f},{np.percentile(v[1],97.5):.2f}] seeds "+"/".join(f"{a:.2f}" for a in v[2]) for st,v in r.items()),"| base-IT [%.2f,%.2f]"%tuple(np.percentile(r["base"][1]-r["IT"][1],[2.5,97.5])))
print("   definition-answers % of clips under conflict, base -> IT seeds; neutral (label1..N) accuracy base -> IT mean")
for bb in("qwen","af3"):
    for t in TASKS:
        g=lambda st,s:100*np.mean([F((bb,st,s),x)==perm(bb,st,s,t)[GOLD[x]] for x in CL[t]]); a=lambda st,s,n:100*np.mean([cls((bb,st,s,n),x)==GOLD[x] for x in CL[t]])
        print("  ",bb,SH[t],f"D {g('base',1):.0f} -> "+"/".join(f"{g('IT',s):.0f}" for s in(1,2,3)),f"| gen acc {a('base',1,'gen'):.0f} -> {np.mean([a('IT',s,'gen') for s in (1,2,3)]):.0f}")
print("3. off-list answers under neutral namings: real class name or synonym that is NOT in the prompt; and definition text / none")
for bb in("qwen","af3"):
    for st in ST:
        o=[]
        for T,l in((["ravdess_song"],"emotion"),(INT,"intents")):
            for n in("sym","gen"):
                v=[]
                for s in sd(st):
                    E=[D[(bb,st,s,n)].get(x) for t in T for x in CL[t]]; E=[e for e in E if e]; v.append((np.mean([e["kind"]=="hidden" for e in E]),np.mean([e["kind"].startswith("listed") for e in E]),np.mean([e["cls"]==GOLD[x] for x in [x for t in T for x in CL[t] if x in D[(bb,st,s,n)]] for e in [D[(bb,st,s,n)][x]] if e["kind"]=="hidden"] or [np.nan])))
                o.append(f"{l} {n}: off-list name "+"/".join(f"{100*a:.0f}" for a,_,_ in v)+" listed "+"/".join(f"{100*b:.0f}" for _,b,_ in v)+" (off-list right "+"/".join(f"{100*c:.0f}" for *_,c in v)+")")
        print("  ",bb,st," | ".join(o))
