# Which class does an answer name? Used by lib.py and by experiments/. Needs only the prompts in config/ and the symbol maps.
import json,os,re
T0=os.path.expanduser("~/training/symbol_training/")
S=os.path.dirname(os.path.abspath(__file__))
MAP={n:json.load(open(T0+f"symbol_maps/{f}.json")) for n,f in(("sym","fixed_draw1"),("sym2","fixed_draw2"),("gen","generic_shuf1"))}
# definitions
R=os.path.join(S,"..","..","config","data_config","")
def _d(f,k):
    s=open(R+f).read(); s=s[s.index(k):]; s=s[:s.index("Guidelines")]
    return {a.lower():b.strip().lower() for a,b in re.findall(r"^- (\w+): (.+)$",s,re.M)}
DEF={"ravdess_song":_d("ravdess_song_config.py",'prompt_template="""'),"skit_s2i":_d("skit_s2i_config.py",'prompt_template="""')}
DEF["minds14_fr"]=DEF["minds14_ko"]=_d("minds14_config.py",'_PROMPT = """')
def canon(s): return re.sub(r"[^a-z0-9]+","_",s.strip().lower()).strip("_")
def compact(s): return re.sub(r"[^a-z0-9]","",s.lower())
def ed(a,b):
    p=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        q=[i]
        for j,y in enumerate(b,1): q.append(min(p[j]+1,q[-1]+1,p[j-1]+(x!=y)))
        p=q
    return p[-1]
EW={"neutral":"neutral","calm":"calm","relaxed":"calm","peaceful":"calm","happy":"happy","happiness":"happy","joy":"happy","joyful":"happy","sad":"sad","sadness":"sad","sorrow":"sad","sorrowful":"sad","angry":"angry","anger":"angry","rage":"angry","irritation":"angry","fear":"fearful","fearful":"fearful","terror":"fearful","anxiety":"fearful"}
def parse(raw,t,shown):
    """returns (kind, class). shown: class -> displayed name"""
    r=raw.strip().lower(); inv={compact(v):c for c,v in shown.items()}; cr=canon(r)
    if t=="skit_s2i" and cr=="unauthorized_transaction" : cr="unauthorised_transaction"
    if compact(cr) in inv: return "listed",inv[compact(cr)]   # cardIssues = card issues = card_issues
    if r.isdigit() and "label"+r in inv: return "listed",inv["label"+r]   # 7 = label7
    toks=re.findall(r"[^\W_]+",r)
    head=compact(r.split(":")[0])
    if head in inv: return "listed+text",inv[head]
    own={compact(c):c for c in DEF[t]}
    if compact(cr) in own: return "hidden",own[compact(cr)]
    if len(cr)>=8:
        for c,d in DEF[t].items():
            if canon(d)==cr or canon(d) in cr or cr in canon(d): return "definition",c
    if t=="ravdess_song":
        for k in toks:
            if k in EW: return "hidden",EW[k]
    return "other",None
def rescue(raw,shown):
    """nearest shown name by edit distance if unique and close"""
    r=canon(raw.split(":")[0]); d=sorted((ed(r,canon(v)),c) for c,v in shown.items())
    L=max(len(r),1)
    if d[0][0]<d[1][0] and d[0][0]<=2 and len(r)<=8: return d[0][1]
    return None
