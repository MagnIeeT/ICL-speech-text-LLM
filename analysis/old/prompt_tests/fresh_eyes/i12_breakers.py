from i10_position_cells import *
import itertools
# A. natural experiment: Qwen IT/Sym/base seed s share one permutation; AF3 runs do not. Class-centred cell residuals should correlate only when the permutation is shared
print("A. correlation of class-centred name share")
def resid(bb,st,T=INT):
    R=cells(bb,st,T); m=defaultdict(list)
    for r in R: m[(r["t"],r["c"])].append(r["y"])
    return {(r["t"],r["c"],r["s"]):r["y"]-np.mean(m[(r["t"],r["c"])]) for r in R if len(m[(r["t"],r["c"])])==3}
for a,b in((("qwen","IT"),("qwen","Sym")),(("af3","IT"),("af3","Sym")),(("qwen","IT"),("af3","IT")),(("qwen","Sym"),("af3","Sym"))):
    A,B=resid(*a),resid(*b); K=[k for k in A if k in B]; same=np.corrcoef([A[k] for k in K],[B[k] for k in K])[0,1]
    off=[]
    for sh in((2,3,1),(3,1,2)):
        KK=[(k,(k[0],k[1],sh[k[2]-1])) for k in A if (k[0],k[1],sh[k[2]-1]) in B]; off.append(np.corrcoef([A[k] for k,_ in KK],[B[j] for _,j in KK])[0,1])
    print("  ",a,b,f"same seed index r={same:+.2f} (n{len(K)}), mismatched seeds r={np.mean(off):+.2f}")
# B. does definition similarity explain position?
print("B. position slope with extra covariates (class FE): word overlap of the two definitions, overlap of the two names, neutral confusion")
w=lambda s:set(re.findall(r"[a-z]+",s.lower()))-{"a","or","of","the","about","in","to","and","on","for","enquiry","report","request"}
J=lambda a,b:len(w(a)&w(b))/max(1,len(w(a)|w(b)))
for st in("IT","Sym"):
    for bb in("qwen","af3"):
        R=cells(bb,st,INT); G=defaultdict(list)
        for r in R:
            p=perm(bb,st,r["s"],r["t"]); inv={b:a for a,b in p.items()}; c=r["c"]; o=inv[c]
            X=[x for x in CL[r["t"]] if GOLD[x]==c]
            r["f"]=[r["i"],J(DEF[r["t"]][c],DEF[r["t"]][o]),J(c.replace("_"," "),p[c].replace("_"," ")),np.mean([cls((bb,st,r["s"],n),x)==o for x in X for n in("sym","gen")])]
            G[(r["t"],c)].append(r)
        XX=np.concatenate([np.array([r["f"] for r in g])-np.mean([r["f"] for r in g],0) for g in G.values() if len(g)>1]); y=np.concatenate([np.array([r["y"] for r in g])-np.mean([r["y"] for r in g]) for g in G.values() if len(g)>1])
        b,*_=np.linalg.lstsq(XX,y,rcond=None); e=y-XX@b; dof=len(y)-len([g for g in G.values() if len(g)>1])-4; se=np.sqrt((e@e/dof)*np.diag(np.linalg.pinv(XX.T@XX)))
        print("  ",bb,st," ".join(f"{n} {v:+.2f} (t {v/q:+.1f})" for n,v,q in zip(("position","def-sim","name-sim","neutral-conf"),b,se)))
# C. harder clips -> more name following? difficulty = share of OTHER-backbone neutral runs right (independent of the model tested)
print("C. IT name share on hard vs easy clips, within class (difficulty from the other backbone's Sym/Flip neutral runs)")
for bb in("qwen","af3"):
    ob="af3" if bb=="qwen" else "qwen"
    for t in TASKS:
        o=[]
        for s in(1,2,3):
            k=(bb,"IT",s); p=perm(*k,t); num=den=0; h=e_=0
            for c in LAB[t]:
                X=[x for x in CL[t] if GOLD[x]==c]; y=[];z=[]
                for x in X:
                    a=(D[k+("flip",)].get(x) or {}).get("name")
                    if a in(c,p[c]): y.append(a==c); z.append(np.mean([cls((ob,q,r,n),x)==c for q in("Sym","Flip") for r in(1,2,3) for n in("sym","gen")])<.75)
                y=np.array(y);z=np.array(z)
                if len(y) and 0<z.sum()<len(z): W=z.sum()*(~z).sum()/len(z); num+=W*(y[z].mean()-y[~z].mean()); den+=W
            o.append(100*num/den if den else np.nan)
        print("  ",bb,SH[t],"hard-easy name share pts:"," ".join(f"{v:+.0f}" for v in o))
# D. class-level value of the real name: classes helped / hurt by >=15 pts vs BOTH neutral namings, all 3 seeds same sign
print("D. classes where real names help / hurt vs both neutral namings in all 3 seeds (>=10 pts mean)")
for bb in("qwen","af3"):
    for st in("IT","Sym","Flip"):
        up=[];dn=[]
        for t in TASKS:
            for c in LAB[t]:
                X=[x for x in CL[t] if GOLD[x]==c]; r=np.array([[np.mean([cls((bb,st,s,n),x)==c or (n=="real" and c=="abroad" and nz(D[(bb,st,s,n)].get(x,{"raw":""})["raw"])=="away") for x in X]) for n in("real","sym","gen")] for s in(1,2,3)])
                a=r[:,0]-r[:,1:].max(1); b=r[:,0]-r[:,1:].min(1)
                if (a>0).all() and a.mean()>=.1: up.append(SH[t]+":"+c+f"{100*a.mean():+.0f}")
                if (b<0).all() and b.mean()<=-.1: dn.append(SH[t]+":"+c+f"{100*b.mean():+.0f}")
        print("  ",bb,st,"HELP",len(up),up,"HURT",len(dn),dn)
