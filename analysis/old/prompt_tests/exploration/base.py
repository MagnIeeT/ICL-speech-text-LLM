import sys,glob,json,os,re
sys.path.insert(0,os.path.expanduser("~/ICL-speech-text-LLM/analysis/paper"))
from fresh import ck
from difficulty import M
from collections import Counter
maps={"sym":"fixed_draw1","gen":"generic_shuf1"}
mp={n:json.load(open(os.path.expanduser(f"~/training/symbol_training/symbol_maps/{f}.json")))["ravdess_song"] for n,f in maps.items()}
DEF={"no distinct emotional state":"neutral","relaxed, peaceful state":"calm","happiness or positive excitement":"happy","sorrow or disappointment":"sad","irritation or rage":"angry","terror or anxiety":"fearful"}
W={"neutral":"neutral","calm":"calm","relaxed":"calm","peaceful":"calm","happy":"happy","happiness":"happy","joy":"happy","sad":"sad","sadness":"sad","sorrow":"sad","angry":"angry","anger":"angry","rage":"angry","irritation":"angry","fear":"fearful","fearful":"fearful","terror":"fearful","anxiety":"fearful","disgust":"disgust"}
def kind(r,n):
    r=r.strip().lower(); toks=re.findall(r"[a-z0-9]+",r)
    inv={v:k for k,v in mp[n].items()}
    lab=[inv[t] for t in toks if t in inv]
    d=[c for k,c in DEF.items() if k in r]
    if lab: return ("label only" if r in inv else "label+extra"),lab[0]
    if d: return "definition",d[0]
    w=[W[t] for t in toks if t in W]
    if w: return "emotion word",w[0]
    return "other",None
for b,st,ss in [("qwen","base",[1]),("qwen","IT",[1,2,3]),("af3","base",[1]),("af3","IT",[1,2,3])]:
  for s in ss:
    for n in("sym","gen"):
      run,mode=ck(b,st,s)[n]; f=glob.glob(f"{M}/{run}/*_p.json"); assert len(f)==1
      d=[x for x in json.load(open(f[0])) if x["dataset_type"]=="ravdess_song" and x["validation_mode"]==mode]
      K=[kind(x["raw_prediction"],n) for x in d]; g=[x["true_label"].lower() for x in d]; c=Counter(k for k,_ in K)
      cons=[(x["raw_prediction"],x["predicted_label"]) for x,(k,p) in zip(d,K) if k=="label only" and x["predicted_label"].lower()!=p]
      print(b,st,s,n,len(d)," ".join(f"{k}={v/len(d):.0%}" for k,v in c.most_common()),"lenient acc %.2f"%(sum(p==y for (_,p),y in zip(K,g))/len(d)),"map mismatch",len(cons),cons[:2])
      w=[(p,y) for (k,p),y in zip(K,g) if k=="emotion word"]
      print("   word acc",f"{sum(a==b for a,b in w)}/{len(w)}",Counter(x["raw_prediction"][:60] for x in d).most_common(8 if st=="base" else 3))
