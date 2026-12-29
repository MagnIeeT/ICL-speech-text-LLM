# is misspelling rescue trustworthy? accuracy of rescued vs listed answers, and a shuffled null
from lib import *
import random; random.seed(0)
P=table()
for bb in("af3","qwen"):
  for n in("sym","sym2"):
    for st in("base","IT","Sym","Flip","DefCheck","Mixed"):
      A=Counter()
      for k,d in P.items():
        if k[0]!=bb or k[1]!=st or n not in d: continue
        for x,(kd,cl,rs,raw) in d[n].items():
            if kd.startswith("listed"): A["L"]+=1; A["Lc"]+=cl==GOLD[x]
            elif kd=="other":
                A["O"]+=1
                if rs: A["R"]+=1; A["Rc"]+=rs==GOLD[x]; A["N"]+=random.choice(LAB[x[0]])==GOLD[x]
      if A["L"]: print(bb,n,st,f"listed acc {A['Lc']/A['L']:.2f} (n={A['L']}) | misspelt/other {A['O']}, rescued {A['R']}, acc of rescued {A['Rc']/max(A['R'],1):.2f}, random-name null {A['N']/max(A['R'],1):.2f}")
