# One checkpoint, several views of the same task: both clues, names only, definitions only (symbols), definitions only (label1..N).
# How to combine them WITHOUT any correct answers? majority vote vs Dawid-Skene (learns, from agreement alone, which view to trust for which class).
from best_of_both import *
SDS=(1,2,3); A1={"qwen":"qa","af3":"af"}; NO={}
for bb in A1:
    for st in("IT","Sym","Flip"):
        for s in SDS:
            D=rows(f"2026-12-29/no_{A1[bb]}_{st}_s{s}","original"); run=AF3_FLIPPED[(st,s)] if bb=="af3" else f"2026-12-29/cf_qa_{st}_s{s}"; L=maps(bb,st,s,run)
            for t in TASKS:
                ix={c:i for i,c in enumerate(LAB[t])}; inv={v.lower():k.lower() for k,v in L[t].items()}; idn={k:k for k in LAB[t]}
                a=[parse(D[x]["raw_prediction"],t,idn)[1] if x in D else None for x in BT[t]]
                NO[(bb,st,s,"right",t)]=np.array([ix.get(c,-1) for c in a]); NO[(bb,st,s,"wrong",t)]=np.array([ix.get(inv.get(c),-1) for c in a])   # wrong names: the name's definition owner
def view(bb,st,s,w,v,t): return NO[(bb,st,s,w,t)] if v=="name" else Y[(bb,st,s,{"both":N[w]}.get(v,v),t)]
def mv(A,K):
    C=np.stack([(A==c).sum(0) for c in range(K)]).astype(float)
    for j,m in enumerate(A): C[m[m>=0],np.where(m>=0)[0]]+=1e-3*(len(A)-j)
    return C
def ds(A,K,diag=2.,off=.1,it=30):
    """Dawid-Skene EM; answers -1 = own category; prior: each view is mostly right (diag) but may confuse anything (off)"""
    V=len(A); O=np.eye(K+1)[A]            # V,N,K+1
    C=mv(A,K).T+1e-3; q=C**2; q/=q.sum(1,keepdims=True); pr=np.full((K,K+1),off); pr[np.arange(K),np.arange(K)]+=diag
    for _ in range(it):
        cm=np.einsum("nk,vno->vko",q,O)+pr; cm/=cm.sum(2,keepdims=True); p=q.sum(0)+1; p/=p.sum()
        l=np.log(p)[None]+np.einsum("vno,vko->nk",O,np.log(cm)); q=np.exp(l-l.max(1,keepdims=True)); q/=q.sum(1,keepdims=True)
    return q.argmax(1)
SETS={"both+sym+gen":("both","sym","gen"),"name+gen+both":("both","gen","name"),"name+sym+gen+both":("both","sym","gen","name"),"name+sym+gen":("sym","gen","name")}
def pred(bb,st,s,w,t,vs,how):
    A=np.stack([view(bb,st,s,w,v,t) for v in vs]); K=len(LAB[t])
    return (np.where((A>=0).any(0),mv(A,K).argmax(0),-1) if how=="vote" else ds(A,K))==G[t]
if __name__=="__main__":
    print("accuracy names right / names wrong; mean of 3 seeds"); print(f"{'':34}"+"".join(f"{bb+' '+t[:4]+t[-2:]:>15}" for bb in("qwen","af3") for t in TASKS)+"   average of 4: qwen, af3")
    def line(nm,f):
        R=np.array([[[100*np.mean([f(bb,s,w,t).mean() for s in SDS]) for w in("right","wrong")] for t in TASKS] for bb in("qwen","af3")])
        print(f"{nm:34}"+"".join(f"{R[b,i,0]:8.0f} /{R[b,i,1]:4.0f} " for b in(0,1) for i in range(4))+"   "+", ".join("%.1f / %.1f"%tuple(R[b].mean(0)) for b in(0,1)))
    for st in("IT","Sym","Flip"):
        for v in("both","name","sym","gen"): line(f"{st} one prompt: {v}",lambda bb,s,w,t:view(bb,st,s,w,v,t)==G[t])
        for k,vs in SETS.items():
            for how in("vote","DS"): line(f"{st} {how} {k}",lambda bb,s,w,t:pred(bb,st,s,w,t,vs,how))
        print()
