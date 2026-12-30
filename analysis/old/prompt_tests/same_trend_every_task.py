# Correct names. Does the missing-definition trend hold on EACH task and seed? full = all definitions, half = half missing (correct class always among them), none = names only.
from is_it_a_few_classes import acc
from missing_definition import *
rng=np.random.default_rng(0)
A={(bb,st,v,t):np.stack([100*acc(bb,st,s,v,t) for s in SDS]) for bb in bbs for st in("IT","Sym","Flip") for v in("both","half","name") for t in TASKS}
def ci(x,y=None):
    """95% over clips and seeds; x,y = seeds x clips. y given: difference of two independent strategies on the same clips"""
    n=x.shape[1]; o=[]
    for _ in range(2000):
        i=rng.integers(0,n,n); a=x[rng.integers(0,3,3)][:,i].mean(); o.append(a-(0 if y is None else y[rng.integers(0,3,3)][:,i].mean()))
    return "[%.0f, %.0f]"%tuple(np.percentile(o,[2.5,97.5]))
if __name__=="__main__":
    for bb in bbs:
        print(f"\n{bb}")
        for t in TASKS:
            print(f" {t:13}"," | ".join(f"{st} "+", ".join(f"{A[bb,st,v,t].mean():.0f}" for v in("both","half","name")) for st in("IT","Sym","Flip"))," (full, half, none)")
            for st in("IT","Sym","Flip"):
                d=A[bb,st,"half",t]-A[bb,st,"name",t]; print(f"     {st:5} half - none {d.mean():+5.1f} {ci(d):12} seeds {np.round(d.mean(1),1)}")
            i,f,y=A[bb,"IT","half",t],A[bb,"Flip","half",t],A[bb,"Sym","half",t]; k=lambda st:np.array([100*(A[bb,st,"half",t][s][A[bb,st,"name",t][s]>0]>0).mean() for s in range(3)])
            print(f"     half missing: IT - Flip {i.mean()-f.mean():+.1f} {ci(i,f)}, IT - Sym {i.mean()-y.mean():+.1f} {ci(i,y)} | known names kept, per seed: IT {np.round(k('IT'))} Sym {np.round(k('Sym'))} Flip {np.round(k('Flip'))}")
