import sys; sys.path.insert(0,"/home/aneeraj/ICL-speech-text-LLM/docs/results/acl_analysis"); sys.dont_write_bytecode=True
from lib import *
for t in TASKS: print(t,len([k for k in KEEP if k[0]==t]),LAB[t]); print(DEF[t])
print(Counter((k[0],GOLD[k]) for k in KEEP))
C=core()
for k in (("qwen","IT",1),("af3","IT",1),("qwen","Sym",1)):
    for n,(r,m) in C[k].items():
        R=rows(r,m); x=next(iter(R.items())); print(k,n,r,m,len(R)); print({a:(str(b)[:300]) for a,b in x[1].items()})
for n in MAP: print(n,{t:MAP[n][t] for t in TASKS})
