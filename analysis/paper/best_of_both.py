# can IT, Sym and Flip be combined? accuracy when names are RIGHT and when names are WRONG (definition counts as correct), majority vote, ties broken by the first member
from per_task import *
import itertools
def lab(bb,st,s,n,t):
    """class index per clip (-1 none). n: real, sym, gen, flip(class whose definition carries the answered name)"""
    ix={c:i for i,c in enumerate(LAB[t])}
    if n!="flip": return np.array([ix.get((lambda e:(e[2] or e[1]) if e else None)(P[(bb,st,s)][n].get(x)),-1) for x in BT[t]])
    run=AF3_FLIPPED[(st,s)] if bb=="af3" else f"2026-12-29/cf_qa_{st}_s{s}"; L=maps(bb,st,s,run); D=rows(run,"flipped"); inv={v.lower():k.lower() for k,v in L[t].items()}; idn={k:k for k in LAB[t]}
    return np.array([ix.get(inv.get(parse(D[x]["raw_prediction"],t,idn)[1]),-1) if x in D else -1 for x in BT[t]])
Y={}; G={t:np.array([LAB[t].index(GOLD[x]) for x in BT[t]]) for t in TASKS}
for bb in("qwen","af3"):
    for st in("IT","Sym","Flip"):
        for s in(1,2,3):
            for n in("real","sym","gen","flip"):
                for t in TASKS: Y[(bb,st,s,n,t)]=lab(bb,st,s,n,t)
def vote(ms,t):
    A=np.stack([Y[(*m,t)] for m in ms]); K=len(LAB[t]); C=np.stack([(A==c).sum(0) for c in range(K)]).astype(float)
    for j,m in enumerate(A): C[m[m>=0],np.where(m>=0)[0]]+=1e-3*(len(A)-j)      # tie: earlier member wins
    return np.where((A>=0).any(0),C.argmax(0),-1)      # nobody gave a valid label: wrong, not class 0
N={"right":"real","wrong":"flip"}
def res(f,ts):   # f(bb,w)-> list of member lists (one per repetition)
    return {bb:[np.mean([[100*np.mean(vote(ms,t)==G[t]) for t in ts] for ms in f(bb,N[w])]) for w in("right","wrong")] for bb in("qwen","af3")}
same=[(1,1,1),(2,2,2),(3,3,3)]   # same seed = same swapped names on Qwen; AF3 runs all used different swaps, and so do '3 models, same training' rows: their names-wrong numbers mix prompts
S=(1,2,3); lat=[(1,2,3),(2,3,1),(3,1,2),(1,3,2),(2,1,3),(3,2,1)]
one=lambda st,n=None:(lambda bb,w:[[(bb,st,s,n or w)] for s in S]); three=lambda st,n=None:(lambda bb,w:[[(bb,st,s,n or w) for s in p] for p in lat[:3]])
T={"-- single model --":None,"IT, names shown":one("IT"),"Sym, names shown":one("Sym"),"Flip, names shown":one("Flip"),"IT, names hidden (label1..N)":one("IT","gen"),"Sym, names hidden (symbols)":one("Sym","sym"),"Sym, names hidden (label1..N)":one("Sym","gen"),"Flip, names hidden (symbols)":one("Flip","sym"),
"-- one model, 3 prompts (shown, symbols, label1..N) --":None,**{f"{st}, 3 prompts":(lambda st:(lambda bb,w:[[(bb,st,s,w),(bb,st,s,"sym"),(bb,st,s,"gen")] for s in S]))(st) for st in("IT","Sym","Flip")},
"-- 3 models, same training (control) --":None,"IT x3, names shown":three("IT"),"Sym x3, names shown":three("Sym"),"Sym x3, symbols":three("Sym","sym"),"Flip x3, names shown":three("Flip"),
"-- 3 models, IT + Sym + Flip --":None,"all with names shown":lambda bb,w:[[(bb,"IT",a,w),(bb,"Sym",b,w),(bb,"Flip",c,w)] for a,b,c in same],
"your idea: IT names, Sym symbols, Flip symbols":lambda bb,w:[[(bb,"IT",a,w),(bb,"Sym",b,"sym"),(bb,"Flip",c,"sym")] for a,b,c in same],
"IT names, Sym symbols, Flip names":lambda bb,w:[[(bb,"IT",a,w),(bb,"Sym",b,"sym"),(bb,"Flip",c,w)] for a,b,c in same],
"IT names, Sym label1..N, Flip names":lambda bb,w:[[(bb,"IT",a,w),(bb,"Sym",b,"gen"),(bb,"Flip",c,w)] for a,b,c in same]}
if __name__=="__main__":
    print(f"{'names right / names wrong':50}  banking: Qwen      AF3        | emotion: Qwen      AF3")
    for k,f in T.items():
        if f is None: print(k); continue
        a,b=res(f,TASKS[1:]),res(f,TASKS[:1]); print(f"  {k:48}  {a['qwen'][0]:3.0f} / {a['qwen'][1]:3.0f}   {a['af3'][0]:3.0f} / {a['af3'][1]:3.0f}   |  {b['qwen'][0]:3.0f} / {b['qwen'][1]:3.0f}   {b['af3'][0]:3.0f} / {b['af3'][1]:3.0f}")
