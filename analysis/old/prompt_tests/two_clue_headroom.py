# Same checkpoint, each clue alone: how often is at least one right, and does the normal prompt (both clues) get those clips?
import contextlib,io
with contextlib.redirect_stdout(io.StringIO()):
    from names_only_test import Z,X,BT,TASKS,sd
import numpy as np
print("NAME = names only right, DEF = definitions only right (label1..N) | both prompt | either clue right (ceiling) | lost: a clue alone is right but the normal prompt is wrong: name only / def only / both clues")
for bb in("qwen","af3"):
    for t in TASKS:
        for st in("IT","Sym","Flip"):
            o=[]
            for s in sd(st):
                n=Z[(bb,st,s,t)]>0; x=X[(bb,st,s,t)]>0; d=x[2]; r=x[0]
                o.append([n.mean(),d.mean(),r.mean(),(n|d).mean(),(n&~d&~r).mean(),(d&~n&~r).mean(),(n&d&~r).mean(),(n&~d).mean(),(d&~n).mean()])
            m=100*np.mean(o,0); print(f"{bb:5}{t:13}{st:5} NAME {m[0]:.0f} DEF {m[1]:.0f} | both {m[2]:.0f} | either {m[3]:.0f} | lost {m[4]:.1f} / {m[5]:.1f} / {m[6]:.1f} | only name right {m[7]:.0f}, only def right {m[8]:.0f}")
