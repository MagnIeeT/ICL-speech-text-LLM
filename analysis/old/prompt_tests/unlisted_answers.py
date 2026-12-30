# What a checkpoint says when its answer is not one of the listed symbols (symbol prompt, all clips).
import contextlib,io,re
from collections import Counter
with contextlib.redirect_stdout(io.StringIO()): from lib import *
from fresh import ck
import difflib
norm=lambda z:re.sub(r"[^a-z0-9]","",str(z).lower())
for bb in("af3","qwen"):
    for st in("IT","Sym","Flip"):
        C=Counter(); n=0; ex=[]; T=Counter()
        for s in(1,2,3):
            run,mode=ck(bb,st,s)["sym"]
            for (t,j),x in rows(run,mode).items():
                n+=1; p=norm(x["raw_prediction"]); sh={norm(MAP["sym"][t][l]):l for l in LAB[t]}; real={norm(l):l for l in LAB[t]}
                if p in sh: C["listed symbol"]+=1; continue
                T[t]+=1
                best=max(sh,key=lambda q:difflib.SequenceMatcher(None,p,q).ratio()); r=difflib.SequenceMatcher(None,p,best).ratio()
                k="a real class name" if p in real else "starts with a listed symbol" if any(p.startswith(q) for q in sh) else "close to a listed symbol" if r>=.6 else "other"
                C[k]+=1
                if len(ex)<400: ex.append((k,x["raw_prediction"][:40],best))
        print(bb,st,{k:f"{100*v/n:.1f}%" for k,v in C.most_common()},dict(T)); print("   ",Counter(ex).most_common(8))
