# common + repaired parser: camelCase / missing underscores / bare digits count as the listed name
from common import *
nz=lambda s: re.sub(r"[^a-z0-9]","",s.lower())
def shown(k,t):
    n=k[3]
    if n in("real","flip"): return {c:c for c in LAB[t]}
    return {a.lower():b.lower() for a,b in MAP[n][t].items()}
SY={"skit_s2i":{"loan":"loan_query","loans":"loan_query"},}
fixed=Counter()
for k in D:
    for x,e in D[k].items():
        fld="name" if k[3]=="flip" else "cls"
        if e[fld]: continue
        t=x[0]; r=e["raw"]; inv={nz(v):c for c,v in shown(k,t).items()}
        for cand in (nz(r),nz(r.split(":")[0])):
            hit=inv.get(cand) or inv.get(cand+"s") or (inv.get(cand[:-1]) if cand.endswith("s") else None)
            if not hit and k[3]=="gen" and re.fullmatch(r"\d{1,2}",cand): hit=inv.get("label"+cand)
            if hit: break
        if hit:
            e[fld]=hit; e["kind"]="listed~"; fixed[(k[0],k[1],k[3])]+=1
            if fld=="name": e["dcls"]={b:a for a,b in perm(*k[:3],t).items()}[hit]
if __name__=="__main__":
    print(fixed); os.system("true")
    rem=defaultdict(Counter)
    for k in D:
        for x,e in D[k].items():
            if not e["name" if k[3]=="flip" else "cls"]: rem[(k[0],k[1],k[3])][(SH[x[0]],e["raw"][:30])]+=1
    for k,c in rem.items(): print(k,sum(c.values()),c.most_common(9))
