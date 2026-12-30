# Two short paragraphs of the paper in macro F1 (x100), same scoring as main_f1.py: (a) majority vote of Sym over three prompts
# (normal, symbols, label1..N) with all or half of the definitions, (b) Mixed training (Qwen2-Audio, one run),
# (c) calibration with silent audio (run 1 of each strategy): Score = best-scoring listed name, Cal = score minus score on silence, Ens = mean of real names and label1..N. Usage: python short_ablations.py OUT.json
from main_f1 import *
from missing_definition_methods import mvote
if __name__=="__main__":
    out={}; m=lambda a:(round(float(np.mean(a)),1),round(float(np.std(a,ddof=1)),1)) if len(a)>1 else (round(float(np.mean(a)),1),None)
    def put(k,rows):
        a=np.array(rows); out[k]={"mean":m(a.mean(1)),"tasks":{t:round(float(a[:,j].mean()),1) for j,t in enumerate(TASKS)}}; print(k,out[k])
    for bb in bbs:
        for st in("IT","Sym"):
            for c in("both","half"): put(f"{bb}|{st}|{c}",[[f1(Y1[bb,st,s,c,t],g[t],K[t]) for t in TASKS] for s in SDS])
        for c in("full","half"):
            G3=lambda s,t:[np.asarray(view(bb,"Sym",s,"right",v,t) if c=="full" else MD[bb,"Sym",s,v,t]) for v in("both","sym","gen")]
            put(f"{bb}|Sym vote|{c}",[[f1(mvote(G3(s,t),K[t]),g[t],K[t]) for t in TASKS] for s in SDS])
            put(f"{bb}|Sym symbols only|{c}",[[f1(G3(s,t)[1],g[t],K[t]) for t in TASKS] for s in SDS])
    for v,n in(("real","both"),("sym","sym"),("gen","gen")): put(f"qwen|Mixed|{n}",[[f1(np.asarray(lab("qwen","Mixed",1,v,t)),g[t],K[t]) for t in TASKS]])
    for n in("both","sym","gen"): 
        for st in("IT","Sym","Flip"): put(f"qwen|{st}|{n}|run1",[[f1(Y1["qwen",st,1,n,t],g[t],K[t]) for t in TASKS]])
    CAL={"qwen":{x:f"2026-12-21/cal_qa_{x}" for x in("base","IT","Sym","Mixed")},"af3":{x:f"2026-12-21/cal_af_{x}" for x in("base","IT","Sym")}}
    for bb,d in CAL.items():
        for st,r in d.items():
            L={}; Y={}
            for n,mode in(("both","original"),("gen","fixed")):
                D=rows(r,mode)
                for t in TASKS:
                    ok=[i for i,x in enumerate(BT[t]) if x in D and D[x].get("label_scores")]; Y[n,t]=g[t][ok]   # clips without scores are left out of Score, Cal and Ens
                    if len(ok)<len(BT[t]): print("  clips without scores:",r,mode,t,len(BT[t])-len(ok))
                    sc=[{k.lower():v for k,v in D[BT[t][i]]["label_scores"].items()} for i in ok]
                    L[n,t]=np.array([[q[c.lower()] for c in LAB[t]] for q in sc])   # clip x class x (audio, silence)
            nm=lambda a:a-np.logaddexp.reduce(a,axis=1,keepdims=True)
            for n in("both","gen"):
                put(f"{bb}|{st}|{n}|Score",[[f1(L[n,t][:,:,0].argmax(1),Y[n,t],K[t]) for t in TASKS]])
                put(f"{bb}|{st}|{n}|Cal",[[f1((L[n,t][:,:,0]-L[n,t][:,:,1]).argmax(1),Y[n,t],K[t]) for t in TASKS]])
            put(f"{bb}|{st}|Ens",[[f1((nm(L["both",t][:,:,0])+nm(L["gen",t][:,:,0])).argmax(1),Y["both",t],K[t]) for t in TASKS]])
    c=ix("ravdess_song")["sad"]; w=g["ravdess_song"]==c
    for n,v in(("both","real"),("gen","gen"),("sym","sym")): q=np.asarray(lab("qwen","Mixed",1,v,"ravdess_song"))[w]; out[f"qwen|Mixed|{n}|sad recall"]=round(100*float((q==c).mean()),1); print(f"qwen|Mixed|{n}|sad recall",out[f"qwen|Mixed|{n}|sad recall"],Counter(LAB["ravdess_song"][i] if i>=0 else "-" for i in q))
    json.dump(out,open(sys.argv[1],"w"),indent=1)
