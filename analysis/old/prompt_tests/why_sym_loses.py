# with real names, where does Sym lose to IT? naming by naming, class by class
from lib import *
P=table(); BT={t:sorted(x for x in KEEP if x[0]==t) for t in TASKS}; rng=np.random.default_rng(0)
seeds=lambda bb,st:[s for s in(1,2,3) if (bb,st,s) in P]
def acc(bb,st,n,t,s,sel=None):
    xs=[x for x in BT[t] if sel is None or sel(GOLD[x])]; return 100*np.mean([(lambda e:bool(e) and (e[2] or e[1])==GOLD[x])(P[(bb,st,s)][n].get(x)) for x in xs])
print("credited accuracy: real / symbols / label1..N ; and invalid answers with real names")
for bb in("qwen","af3"):
    for st in("base","IT","Sym","Flip","Mixed","DefCheck"):
        if not seeds(bb,st): continue
        o=[]
        for t in TASKS:
            v=[np.mean([acc(bb,st,n,t,s) for s in seeds(bb,st)]) if all(n in P[(bb,st,s)] for s in seeds(bb,st)) else float("nan") for n in("real","sym","gen")]; o.append(f"{t[:4]+t[-2:]} {v[0]:.0f}/{v[1]:.0f}/{v[2]:.0f}")
        inv=100*np.mean([not P[(bb,st,s)]["real"][x][0].startswith("listed") for s in seeds(bb,st) for t in TASKS for x in BT[t] if x in P[(bb,st,s)]["real"]])
        print(f"  {bb} {st:8}"," | ".join(o),f"| not a listed name {inv:.1f}%")
print("\nper class recall with real names: IT, Sym (seed range), Sym with symbols, Sym with label1..N; points of the task gap")
for bb in("qwen","af3"):
    for t in("ravdess_song","skit_s2i"):
        N=len(BT[t]); r=[]
        for c in LAB[t]:
            n=sum(GOLD[x]==c for x in BT[t]); f=lambda st,nm:[acc(bb,st,nm,t,s,lambda g:g==c) for s in(1,2,3)]
            a,b=f("IT","real"),f("Sym","real"); r.append(((np.mean(b)-np.mean(a))*n/N,f"{c}: IT {np.mean(a):.0f} Sym {np.mean(b):.0f} ({min(b):.0f}-{max(b):.0f}) | Sym symbols {np.mean(f('Sym','sym')):.0f} label1 {np.mean(f('Sym','gen')):.0f} | gap points {(np.mean(b)-np.mean(a))*n/N:+.1f}"))
        print(" ",bb,t); [print("     ",x) for _,x in sorted(r)[: 6 if t[0]=="r" else 5]]
print("\nwhere do Qwen sad clips go? real names / symbols / label1..N")
for st in("IT","Sym","Flip","Mixed"):
    print("  ",st,[dict(Counter((P[("qwen",st,s)][n].get(x) or (0,0,0))[2] or (P[("qwen",st,s)][n].get(x) or (0,0,0))[1] for s in seeds("qwen",st) for x in BT["ravdess_song"] if GOLD[x]=="sad").most_common(3)) for n in("real","sym","gen")])
print("RAVDESS without sad clips: ",{(bb,st):round(np.mean([acc(bb,st,"real","ravdess_song",s,lambda g:g!="sad") for s in seeds(bb,st)])) for bb in("qwen","af3") for st in("IT","Sym","Flip")})
