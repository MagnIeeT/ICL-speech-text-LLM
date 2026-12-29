# skit (English transcripts): does hearing the name's own words drive name-following? within-class
from common2 import *
t="skit_s2i"; stem=lambda w: re.sub(r"(ing|ed|es|s|e)$","",w)
STOP={"query","enquiry","the","a","of","my","card","bank"}
toks=lambda s:{stem(w) for w in re.findall(r"[a-z]+",s.lower())}
txt={x:next(D[k][x]["text"] for k in D if x in D[k]) for x in CL[t]}
key={c:{stem(w) for w in c.split("_")}-{stem(w) for w in STOP} for c in LAB[t]}
print(key)
H={x:len(key[GOLD[x]]&toks(txt[x]))>0 for x in CL[t]}
print("clips whose words contain a gold-name word:",np.mean(list(H.values())),{c:round(np.mean([H[x] for x in CL[t] if GOLD[x]==c]),2) for c in LAB[t]})
ok=[c for c in LAB[t] if 0.1<np.mean([H[x] for x in CL[t] if GOLD[x]==c])<0.9]; print("within-class usable:",ok)
def wc(f):
    """within-class difference heard - not heard, weighted by class n overlap"""
    num=den=0
    for c in ok:
        a=[f(x) for x in CL[t] if GOLD[x]==c and H[x]]; b=[f(x) for x in CL[t] if GOLD[x]==c and not H[x]]
        w=len(a)*len(b)/(len(a)+len(b)); num+=w*(np.mean(a)-np.mean(b)); den+=w
    return 100*num/den
print("heard - not heard, points: correct real | sym | gen | flip N | flip D")
for bb in("qwen","af3"):
    for st in ST:
        o=[]
        for s in sd(st):
            k=(bb,st,s); p=perm(*k,t); F=D[k+("flip",)]
            o.append(" ".join(f"{v:+4.0f}" for v in [wc(lambda x: cls(k+(n,),x)==GOLD[x]) for n in("real","sym","gen")]+[wc(lambda x:(F.get(x) or {}).get("name")==GOLD[x]),wc(lambda x:(F.get(x) or {}).get("name")==p[GOLD[x]])]))
        print(bb,st," || ".join(o))
