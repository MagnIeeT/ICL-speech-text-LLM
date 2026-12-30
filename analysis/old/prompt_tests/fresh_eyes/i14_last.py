from i10_position_cells import *
def arr(st,bbs):
    R=sum((cells(b,st,INT) for b in bbs),[]); G=defaultdict(list)
    for i,r in enumerate(R): G[(r["bb"],r["t"],r["c"])].append(i)
    G=[np.array(g) for g in G.values() if len(g)>1]; dm=lambda v:np.concatenate([v[g]-v[g].mean() for g in G])
    return dm,np.array([r["y"] for r in R]),np.array([int(round(r["i"]*13)) for r in R]),np.array([0 if r["t"][:4]=="skit" else 1 for r in R])
rng=np.random.default_rng(3); B=4000
for st in("IT","Sym"):
    for bbs in(("qwen",),("af3",),("qwen","af3")):
        dm,y,ln,ls=arr(st,bbs); Y=dm(y); sl=lambda P:(lambda x:(x*Y).sum()/(x*x).sum())(dm(P[ls,ln]))
        b=sl(np.tile(np.arange(14)/13,(2,1))); z=np.array([sl(np.stack([rng.permutation(14),rng.permutation(14)])/13) for _ in range(B)])
        lo=[]
        for l in(0,1):
            for q in range(14):
                k=~((ls==l)&(ln==q)); yy=y.copy(); # drop a line: neutralise its cells by masking
                dm2,y2,ln2,ls2=dm,y,ln,ls
                R=[r for r in sum((cells(b_,st,INT) for b_ in bbs),[]) if not((0 if r["t"][:4]=="skit" else 1)==l and int(round(r["i"]*13))==q)]
                g=defaultdict(list)
                for r in R: g[(r["bb"],r["t"],r["c"])].append((r["i"],r["y"]))
                xy=np.concatenate([np.array(v)-np.mean(v,0) for v in g.values() if len(v)>1]); lo.append((xy[:,0]*xy[:,1]).sum()/(xy[:,0]**2).sum())
        print(st,"+".join(bbs),f"slope {b:+.2f} line-level p={(1+(np.abs(z)>=abs(b)).sum())/(B+1):.4f} drop-one-line range {min(lo):+.2f}..{max(lo):+.2f}")
print("paired base vs IT seed1, Qwen, same permutation, intents: name share per task and class-cell bootstrap")
def nd(k,t):
    p=perm(*k,t); return np.array([[sum((D[k+('flip',)].get(x) or {}).get('name')==c for x in CL[t] if GOLD[x]==c),sum((D[k+('flip',)].get(x) or {}).get('name')==p[c] for x in CL[t] if GOLD[x]==c)] for c in LAB[t]])
A={t:(nd(("qwen","base",1),t),nd(("qwen","IT",1),t)) for t in INT}; f=lambda ix:np.mean([A[t][0][ix[t]][:,0].sum()/max(1,A[t][0][ix[t]].sum())-A[t][1][ix[t]][:,0].sum()/max(1,A[t][1][ix[t]].sum()) for t in INT])
o=[f({t:rng.integers(0,14,14) for t in INT}) for _ in range(3000)]; print("  diff %.2f [%.2f,%.2f]"%(f({t:np.arange(14) for t in INT}),*np.percentile(o,[2.5,97.5])))
print("strict vs credited accuracy, emotion, IT/Sym under neutral namings (strict = listed string only)")
t="ravdess_song"
for bb in("qwen","af3"):
    for st in("IT","Sym"):
        print("  ",bb,st," ".join(f"{n}: strict "+"/".join(f"{100*np.mean([(D[(bb,st,s,n)].get(x) or {}).get('cls')==GOLD[x] and D[(bb,st,s,n)][x]['kind'].startswith('listed') for x in CL[t]]):.0f}" for s in(1,2,3))+" credited "+"/".join(f"{100*np.mean([cls((bb,st,s,n),x)==GOLD[x] for x in CL[t]]):.0f}" for s in(1,2,3)) for n in("sym","gen")))
print("Qwen Sym fr real-name accuracy before/after repairing camelCase:"," ".join(f"{100*np.mean([cls(('qwen','Sym',s,'real'),x)==GOLD[x] and D[('qwen','Sym',s,'real')][x]['kind']!='listed~' for x in CL['minds14_fr']]):.0f}->{100*np.mean([cls(('qwen','Sym',s,'real'),x)==GOLD[x] for x in CL['minds14_fr']]):.0f}" for s in(1,2,3)))
print("AF3 fr/ko 'away' for abroad:",{(k[1],k[2]):sum(nz(e['raw']).startswith('away') for e in D[k].values()) for k in D if k[0]=='af3' and k[3]=='real'})
