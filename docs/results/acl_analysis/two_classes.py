# the two classes behind the Qwen real-name gap: what is answered under each condition (names+definitions, names only, symbols, label1..N)
from lib import *
P=table(); out=[]
def ans(run,t,c):
    D=rows(run,"original"); return [parse(D[x]["raw_prediction"],t,{k:k for k in LAB[t]})[1] if x in D else None for x in sorted(KEEP) if x[0]==t and GOLD[x]==c]
for t,c in(("ravdess_song","sad"),("skit_s2i","branch_address")):
    print(f"\n{c}: definition = {DEF[t][c]!r}")
    if t=="ravdess_song": print("   fearful:",repr(DEF[t]["fearful"]))
    for st in("base","IT","Sym","Flip","Mixed"):
        S=(1,) if st in("base","Mixed") else (1,2,3); o=[]
        for n in("real","sym","gen"):
            v=[(lambda e:(e[2] or e[1]) if e else None)(P[("qwen",st,s)][n].get(x)) for s in S for x in sorted(KEEP) if x[0]==t and GOLD[x]==c]; k=Counter(v); o.append(f"{n} {100*k[c]/len(v):.0f}% (top wrong {next((f'{a} {100*b/len(v):.0f}%' for a,b in k.most_common() if a!=c),'-')})")
        w=[]
        for s in S:
            r="2026-12-29/no_qa_"+("base" if st=="base" else f"{st}_s{s}")
            if st!="Mixed" and glob.glob(M+r+"/*_p.json"): w+=ans(r,t,c)
        if w: k=Counter(w); o.append(f"NAMES ONLY {100*k[c]/len(w):.0f}% (top wrong {next((f'{a} {100*b/len(w):.0f}%' for a,b in k.most_common() if a!=c),'-')})")
        print("  ",st,"; ".join(o))
