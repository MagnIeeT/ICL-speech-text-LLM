# Majority vote over normal, symbols and label1..N with all definitions: macro F1 per strategy, vote minus IT with intervals, and recall of the two label words. Usage: python vote_classes.py OUT.json
from main_f1 import *
from missing_definition_methods import mvote
if __name__=="__main__":
    O={}
    for bb in bbs:
        for st in("IT","Sym","Flip"):
            for s in SDS:
                for t in TASKS: Y1[bb,st,s,"vote",t]=mvote([Y1[bb,st,s,v,t] for v in("both","sym","gen")],K[t])
            a=np.array([[f1(Y1[bb,st,s,"vote",t],g[t],K[t]) for t in TASKS] for s in SDS]); O[f"{bb}|{st}|vote"]=[a.mean(),a.mean(1).std(ddof=1),*a.mean(0)]
            for t,c in(("ravdess_song","sad"),("skit_s2i","branch_address"),("skit_s2i","ifsc_code")):
                i=ix(t)[c]; w=g[t]==i; O[f"{bb}|{st}|{c}"]={v:round(100*float(np.mean([(Y1[bb,st,s,v,t][w]==i).mean() for s in SDS])),1) for v in("name","gen","sym","both","vote")}
        for n,p in {"Sym vote - IT":[(1,"Sym","vote"),(-1,"IT","both")],"Sym vote - Sym":[(1,"Sym","vote"),(-1,"Sym","both")],"Sym vote - Sym label1":[(1,"Sym","vote"),(-1,"Sym","gen")],"IT vote - IT":[(1,"IT","vote"),(-1,"IT","both")]}.items(): O[f"{bb}|{n}"]=mean_ci(bb,p)
    for k,v in O.items(): print("OUT",k,np.round(v,1) if isinstance(v,list) else v)
    json.dump({k:[float(x) for x in v] if isinstance(v,list) else v for k,v in O.items()},open(sys.argv[1],"w"),indent=1)
