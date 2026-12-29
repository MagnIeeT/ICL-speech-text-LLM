from lib import *
P=table()
for n in("sym","sym2","gen"):
    for t in TASKS: assert set(shown(n,t))==set(DEF[t]),(n,t,set(shown(n,t))^set(DEF[t]))
g=lambda t:[k for k in KEEP if k[0]==t]
print("sizes",{t:len(g(t)) for t in TASKS})
print("accuracy: strict / +misspelling rescue / +hidden name or definition credited ; kinds")
for k,d in P.items():
    for n in("real","sym","sym2","gen"):
        if n not in d: continue
        o=[]
        for t in TASKS:
            ks=[x for x in g(t) if x in d[n]]; N=len(ks)
            a=sum(d[n][x][0]=="listed" and d[n][x][1]==GOLD[x] for x in ks)/N
            b=sum((d[n][x][2])==GOLD[x] for x in ks)/N
            c=sum((d[n][x][2] or d[n][x][1])==GOLD[x] for x in ks)/N
            kd=Counter(d[n][x][0] for x in ks)
            o.append(f"{t[:4]+t[-2:]} {a:.2f}/{b:.2f}/{c:.2f} L{(kd['listed']+kd['listed+text'])/N:.0%} H{kd['hidden']/N:.0%} D{kd['definition']/N:.0%} O{kd['other']/N:.0%}")
        print(*k,n,"|"," | ".join(o))
