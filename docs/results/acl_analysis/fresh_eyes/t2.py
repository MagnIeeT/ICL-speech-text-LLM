from common import *
# what do "other"/"hidden"/"definition" raw strings look like
for k in D:
    if k[2]!=1: continue
    for t in TASKS:
        c=Counter((v["kind"],v["raw"][:50]) for x,v in D[k].items() if x[0]==t and not v["kind"]=="listed")
        if sum(c.values())>5: print(k,SH[t],sum(c.values()),c.most_common(7))
