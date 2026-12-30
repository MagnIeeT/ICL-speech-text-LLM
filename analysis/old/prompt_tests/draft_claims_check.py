# checks three claims of the 21 Dec draft against controls
from lib import *
P=table(); BT={t:sorted(x for x in KEEP if x[0]==t) for t in TASKS}; ok=lambda e,x:bool(e) and (e[2] or e[1])==GOLD[x]; st_=lambda e,x:bool(e) and e[0]=="listed" and e[1]==GOLD[x]; on=lambda e:bool(e) and e[0]=="listed"
print("claim 1: pre-trained models cannot use definitions with meaningless names. accuracy label1..N: exact format / answer understood")
for bb in("qwen","af3"):
    Q=P[(bb,"base",1)]["gen"]
    print("  ",bb," ".join(f"{t[:4]+t[-2:]} {np.mean([st_(Q.get(x),x) for x in BT[t]]):.2f}/{np.mean([ok(Q.get(x),x) for x in BT[t]]):.2f}" for t in TASKS),"| kinds",Counter(Q[x][0] for t in TASKS for x in BT[t] if x in Q).most_common(4),"| e.g.",[Q[x][3][:45] for x in BT["skit_s2i"][5:8]])
print("claim 2: real names fix far more than they break for IT, balanced for Sym. clips fixed/broken against label1..N, on-list only, by naming; control = symbols")
for bb in("qwen","af3"):
    for st in("IT","Sym","Flip"):
        o=[]
        for s in(1,2,3):
            q=P[(bb,st,s)]
            for n in("real","sym"):
                k=[x for t in TASKS for x in BT[t] if on(q["gen"].get(x)) and (n=="real" and on(q["real"].get(x)) or n=="sym" and on(q["sym"].get(x)))]
                f=sum(ok(q[n][x],x) and not ok(q["gen"][x],x) for x in k); b=sum(ok(q["gen"][x],x) and not ok(q[n][x],x) for x in k); o.append((n,f,b))
        print("  ",bb,st,"real:",[f"{f}/{b}" for n,f,b in o if n=="real"],"symbols:",[f"{f}/{b}" for n,f,b in o if n=="sym"])
print("claim 3: Qwen Sym never says 'sad' with real names (3 seeds):",[sum(P[("qwen","Sym",s)]["real"].get(x,(0,0))[1]=="sad" for x in BT["ravdess_song"]) for s in(1,2,3)],"Flip",[sum(P[("qwen","Flip",s)]["real"].get(x,(0,0))[1]=="sad" for x in BT["ravdess_song"]) for s in(1,2,3)],"IT",[sum(P[("qwen","IT",s)]["real"].get(x,(0,0))[1]=="sad" for x in BT["ravdess_song"]) for s in(1,2,3)],"gold",sum(GOLD[x]=="sad" for x in BT["ravdess_song"]))
