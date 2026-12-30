import sys,os; sys.path.insert(0,os.getcwd())
from main_f1 import *
from missing_definition_methods import mvote
def acc(p,t): return 100*(np.asarray(p)==g[t]).mean()
def auc(s,y):
    s=np.asarray(s,float); y=np.asarray(y,bool); a,b=s[y],s[~y]
    return float(((a[:,None]>b).mean()+.5*(a[:,None]==b).mean())) if len(a) and len(b) else np.nan
M=lambda f:round(float(np.mean([f(s,t) for s in SDS for t in TASKS])),1)
Y=lambda bb,st,s,v,t:np.asarray(Y1[bb,st,s,v,t])
print("accuracy x100, mean over 4 tasks and 3 runs")
for bb in bbs:
    print("==",bb)
    for v in("both","half"):
        a={st:M(lambda s,t:acc(Y(bb,st,s,v,t),t)) for st in("IT","Sym","Flip")}
        o=M(lambda s,t:100*np.mean([Y(bb,st,s,v,t)==g[t] for st in("IT","Sym","Flip")],0).astype(bool).mean())
        # control: oracle over three runs of IT only
        c=round(float(np.mean([100*np.any([Y(bb,"IT",s,v,t)==g[t] for s in SDS],0).mean() for t in TASKS])),1)
        print(v,a,"oracle over strategies",o,"| oracle over 3 IT runs",c)
    for st in("IT","Sym","Flip"):
        V=("both","sym","gen")
        one=M(lambda s,t:acc(Y(bb,st,s,"both",t),t)); vote=M(lambda s,t:acc(mvote([Y(bb,st,s,v,t) for v in V],K[t]),t))
        orc=M(lambda s,t:100*np.any([Y(bb,st,s,v,t)==g[t] for v in V],0).mean())
        ag=lambda s,t:sum((Y(bb,st,s,v,t)==Y(bb,st,s,"both",t)).astype(int) for v in("sym","gen"))
        full=M(lambda s,t:acc_sub(s,t)) if 0 else None
        A=[];C=[];W=[]
        for s in SDS:
            for t in TASKS:
                k=ag(s,t); ok=Y(bb,st,s,"both",t)==g[t]; A.append(auc(k,ok)); C.append((k==2).mean()); W.append([ok[k==j].mean() if (k==j).any() else np.nan for j in(0,1,2)])
        print(st,"normal",one,"vote",vote,"oracle over 3 prompts",orc,"| agreement predicts correct: AUROC %.2f"%np.nanmean(A),"acc when 0/1/2 others agree",np.round(100*np.nanmean(W,0),0),"share all agree %.0f%%"%(100*np.mean(C)))
