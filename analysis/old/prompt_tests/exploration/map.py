import glob,os,re,json
from collections import Counter
R=os.path.expanduser("~/training/symbol_training/")
logs={}
for l in glob.glob(R+"logs_inference/**/*.log",recursive=True):
    logs.setdefault(os.path.basename(l)[:-4],[]).append(l)
rows=[]
for f in sorted(glob.glob(R+"metrics/2026-09-0*/*/*_p.json")):
    n=os.path.basename(os.path.dirname(f)); s=n[:6]; day=f.split('/')[-3]
    c=[l for k,v in logs.items() for l in v if k.startswith(s) and day in l]
    ck=""
    for l in c:
        h=open(l,errors="ignore").read(6000); m=re.search(r"checkpoints/(\S+?\.pt)",h)
        if m: ck=m.group(1)
        extra=re.findall(r"(?:FEW|SHOT|NUM_EX|INPUT_MODE|PROMPT_VAR|VALIDATION_MODES?|Symbol Map)[^\n]{0,80}",h,re.I)[:3]
    if os.path.getsize(f)<3e6: continue
    d=json.load(open(f)); m=sorted({x["validation_mode"] for x in d}); t=len({x["dataset_type"] for x in d})
    print(day[5:],n[:9],n.split("tes_")[-1][:40],"|",ck[:85],"|",m,t,len(d))
