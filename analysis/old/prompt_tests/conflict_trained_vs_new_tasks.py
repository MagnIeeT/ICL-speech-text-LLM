# B: conflict on trained vs unseen label sets, AF3, all single-label tasks in the flipped runs
from lib import *
F={"base":["2026-09-02/153300_*"],"IT":["2026-09-02/151142_*","2026-09-02/151202_*","2026-09-02/152553_*"],"Sym":["2026-09-02/152609_*","2026-09-02/152628_*","2026-09-02/152838_*"],"Flip":["2026-09-03/015906_*","2026-09-03/020043_*","2026-09-03/020129_*"]}
cn=lambda s:canon(s.split(":")[0])
for st,rs in F.items():
    acc=defaultdict(list)
    for r in rs:
        L=logmap(r,0); f=glob.glob(M+r+"/*_p.json")[0]
        by=defaultdict(list)
        for x in json.load(open(f)): by[x["dataset_type"]].append(x)
        for t in("cremad","minds14_en","skit_s2i","minds14_fr","minds14_ko","ravdess_song","speech_commands","sprsound"):
            if not L.get(t): continue
            m={cn(k):cn(v) for k,v in L[t][0].items()}; inv={v:k for k,v in m.items()}; c=Counter(); n=0
            for i,x in enumerate(by[t]):
                raw,p,g=cn(x["raw_prediction"]),cn(x["predicted_label"]),cn(x["true_label"])
                if i<4: continue          # first batch is saved in shown-name space, skip
                if g not in m: continue
                n+=1; c["D" if raw==m[g] else "N" if raw==g else "o"]+=1
            if n: acc[t].append((c["D"]/n,c["N"]/n,n))
    print(st," | ".join(f"{t} DEF {np.mean([a[0] for a in v]):.0%} NAME {np.mean([a[1] for a in v]):.0%} (n={v[0][2]})" for t,v in acc.items()))
