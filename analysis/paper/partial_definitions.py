# Correct names everywhere. Are SOME definitions worse than NONE? And are wrong answers pulled to the classes that still have a definition?
from missing_definition import *
import random
ENUM={"ravdess_song":"RAVDESS_SONG","skit_s2i":"SKIT_S2I","minds14_fr":"MINDS14_FR","minds14_ko":"MINDS14_KO"}
KEY=lambda t:t
def undefined(t,x):   # same draw as dataload/multi_task_dataset.py
    g=GOLD[x]; oth=[c for c in LAB[t] if c!=g]; n=max(len(LAB[t])//2-1,0); return {g,*random.Random(f"{KEY(t)}|{IDS[t][x[1]]['text']}|{g}").sample(oth,n)}
# the log prints the first prompt of every task: pick the key format that reproduces all of them
import re
L=open(T0+"logs_inference/2026-12-29/md_qa_IT_s1.log",errors="ignore").read(); SEEN={}
for t,x in re.findall(r"VAL prompt \[(\w+)\]:\n(.*?)(?=\n\d{4}-\d\d-\d\d )",L,re.S): SEEN.setdefault(t,{c for c in LAB[t] if re.search(rf"(?m)^\s*-\s*{c}\s*$",x)})
for KEY in(lambda t:t,lambda t:"DatasetType."+ENUM[t]):
    okk=[undefined(t,(t,0))==SEEN[t] for t in TASKS]; print("prompts reproduced:",okk)
    if all(okk): break
assert all(okk)
U={t:[undefined(t,x) for x in BT[t]] for t in TASKS}; ms=lambda a:f"{np.mean(a):.1f} ± {np.std(a,ddof=1):.1f}"; rng=np.random.default_rng(0)
for bb in bbs:
    for st in("IT","Sym","Flip"):
        N,Pp,Ff,W=[],[],[],[]; D=[]
        for s in SDS:
            n=[100*(view(bb,st,s,"right","name",t)==G[t]) for t in TASKS]; p=[100*(MD[bb,st,s,"both",t]==G[t]) for t in TASKS]; f=[100*(view(bb,st,s,"right","both",t)==G[t]) for t in TASKS]; D.append([b-a for a,b in zip(n,p)])
            N.append([x.mean() for x in n]); Pp.append([x.mean() for x in p]); Ff.append([x.mean() for x in f])
            W.append([100*np.mean([LAB[t][a] not in U[t][j] for j,a in enumerate(MD[bb,st,s,"both",t]) if a>=0 and a!=G[t][j]]) for t in TASKS])
        N,Pp,Ff,W=map(np.array,(N,Pp,Ff,W)); B=[]
        for _ in range(1000):
            q=rng.integers(0,3,3); ix=[rng.integers(0,len(G[t]),len(G[t])) for t in TASKS]; B.append(np.mean([np.mean([D[s][i][ix[i]].mean() for s in q]) for i in range(4)]))
        print(f"{bb:5}{st:5} none {ms(N.mean(1))} | half {ms(Pp.mean(1))} | all {ms(Ff.mean(1))} | half minus none {ms((Pp-N).mean(1))} [{np.percentile(B,2.5):.1f}, {np.percentile(B,97.5):.1f}] per task {np.round((Pp-N).mean(0),1)} | wrong answers that go to a class WITH a definition {np.round(W.mean(0))} mean {W.mean():.0f}% (chance about 54 to 60)")
