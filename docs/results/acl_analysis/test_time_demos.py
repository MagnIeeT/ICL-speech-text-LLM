# AF3 TEST, new symbols (fresh): definitions only / demos only / both, strict and credited; test-time demos
from lib import *
R={"IT":{"def":["2026-09-01/232820_i_a","2026-09-01/232856_i_a","2026-09-01/232938_i_a"],"demo":["2026-09-03/021752_i_a","2026-09-03/021805_i_a","2026-09-03/022249_i_a"],"def+demo":["2026-09-03/112131_i_a","2026-09-03/112532_i_a","2026-09-03/112544_i_a"]},
"Sym":{"def":["2026-09-01/233453_i_a","2026-09-01/233509_i_a","2026-09-01/233518_i_a"],"demo":["2026-09-03/111412_i_a","2026-09-03/111419_i_a","2026-09-03/111430_i_a"],"def+demo":["2026-09-03/112713_i_a","2026-09-03/113042_i_a","2026-09-03/113215_i_a"]},
"SymDemo":{"def":["2026-09-01/233544_i_a","2026-09-01/233700_i_a","2026-09-01/233834_i_a"],"demo":["2026-09-03/020535_i_a","2026-09-03/020552_i_a","2026-09-03/020605_i_a"],"def+demo":["2026-09-03/113234_i_a","2026-09-03/180351_i_a","2026-09-03/180403_i_a"]}}
def g(run):
    d,n=run.split("/"); f=glob.glob(M+f"{d}/{n[:6]}*/*_p.json"); assert len(f)==1; return os.path.dirname(f[0])[len(M):]
for st in R:
    for c,rs in R[st].items():
        o=defaultdict(list)
        for r in rs:
            r=g(r); L=logmap(r,0); D=rows(r,"fresh"); D0=rows(r,"original")
            for t in TASKS:
                m={k.lower():v for k,v in L[t][0].items()}; s=[];cr=[];re_=[]
                for x in KEEP:
                    if x[0]!=t or x not in D: continue
                    kd,cl=parse(D[x]["raw_prediction"],t,m); s.append(kd.startswith("listed") and cl==GOLD[x])
                    if kd=="other": cl=rescue(D[x]["raw_prediction"],m)
                    cr.append(cl==GOLD[x])
                    if x in D0: re_.append(parse(D0[x]["raw_prediction"],t,{k:k for k in LAB[t]})[1]==GOLD[x])
                o[t].append((np.mean(s),np.mean(cr),np.mean(re_)))
        bk=np.mean([np.mean(o[t],0) for t in TASKS[1:]],0); em=np.mean(o[TASKS[0]],0)
        print(f"{st:8}{c:9} banking symbols strict {bk[0]:.2f} credited {bk[1]:.2f} realnames {bk[2]:.2f} | emotion strict {em[0]:.2f} credited {em[1]:.2f} real {em[2]:.2f} | per-seed banking strict",[round(float(np.mean([o[t][i][0] for t in TASKS[1:]])),2) for i in range(3)])
