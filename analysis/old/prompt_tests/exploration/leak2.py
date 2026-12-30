import sys,glob,json,os,re,io,contextlib
sys.path.insert(0,os.path.expanduser("~/ICL-speech-text-LLM/analysis/paper"))
with contextlib.redirect_stdout(io.StringIO()):
    import fresh
from fresh import ck
from difficulty import M,GEN
from collections import Counter
def raw(run,mode,T):
    d=json.load(open(glob.glob(f"{M}/{run}/*_p.json")[0]))
    return [x for x in d if x["dataset_type"]==T and x["validation_mode"]==mode]
W={"neutral":"neutral","calm":"calm","happy":"happy","happiness":"happy","sad":"sad","sadness":"sad","sorrow":"sad","angry":"angry","anger":"angry","fear":"fearful","fearful":"fearful","disgust":"disgust"}
can=lambda s:re.sub(r"[\s\-]+","_",s.strip().lower())
print("A. unshown REAL NAME answers per task (exact task name, or emotion word)")
for b in("qwen","af3"):
  for st in("IT","Sym","Flip"):
    for s in(1,2,3):
      c=ck(b,st,s); out=[]
      for n in("sym","gen"):
        for T in("ravdess_song","cremad","skit_s2i","minds14_en","minds14_fr","minds14_ko"):
          d=raw(*c[n],T)
          if not d: continue
          names={can(x["true_label"]) for x in d}
          k=sum(can(x["raw_prediction"]) in names or (T in("ravdess_song","cremad") and any(w in W for w in re.findall("[a-z]+",x["raw_prediction"].lower()))) for x in d)
          out.append(f"{n}/{T}={k}/{len(d)}")
      print(b,st,s," ".join(out))
print("B. leaked class vs the same checkpoint's real-name answer on same item; words used")
for b in("qwen","af3"):
  for s in(1,2,3):
    c=ck(b,"IT",s); R=raw(*c["real"],"ravdess_song")
    for n in("sym","gen"):
      d=raw(*c[n],"ravdess_song"); L=[]
      for x,r in zip(d,R):
        assert x["text"]==r["text"] and x["true_label"].lower()==r["true_label"].lower()
        w=[w for w in re.findall("[a-z]+",x["raw_prediction"].lower()) if w in W]
        if w: L.append((w[0],W[w[0]],r["predicted_label"].lower(),x["true_label"].lower()))
      if len(L)<20: print(b,s,n,"few",len(L)); continue
      print(b,s,n,len(L),"agree with own real-name answer %.0f%%"%(100*sum(a[1]==a[2] for a in L)/len(L)),"acc leak %.2f / real same items %.2f"%(sum(a[1]==a[3] for a in L)/len(L),sum(a[2]==a[3] for a in L)/len(L)),"chance-ish max class",Counter(a[1] for a in L).most_common(1),dict(Counter(a[0] for a in L)))
      print("     real-name picks fearful/calm on same items:",sum(a[2]=="fearful" for a in L),sum(a[2]=="calm" for a in L))
print("C. duplicates"); d=raw(*ck("qwen","IT",1)["real"],"ravdess_song")
print(len(d),len({(x["text"],x["true_label"],tuple(x["token_log_probs"])) for x in d}))
