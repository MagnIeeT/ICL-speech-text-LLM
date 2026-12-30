from lib import *
for r in ["2026-09-02/153300_*","2026-09-02/151142_*","2026-09-03/015906_*"]:
    L=logmap(r,0); D=rows(r,"flipped")
    print(r,{t:len(v) for t,v in L.items() if t in TASKS},{t:sum(k[0]==t for k in D) for t in TASKS})
    for t in ["ravdess_song","minds14_fr"]:
        c=defaultdict(Counter); p=defaultdict(Counter)
        for k,x in D.items():
            if k[0]==t: c[GOLD[k]][x["true_label"].lower()]+=1; p[x["raw_prediction"].lower()[:20]][x["predicted_label"].lower()[:20]]+=1
        print(t,"map",[(k,v) for k,v in L[t][0].items()][:6]); print("  gold->saved gold",{k:dict(v) for k,v in list(c.items())[:7]}); print("  raw->pred",{k:dict(v) for k,v in list(p.items())[:7]})
