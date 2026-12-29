from lib import *
fs=[f for f in glob.glob(M+"2026-08-2*/*_i_qa_*val*/*_p.json")+glob.glob(M+"2026-09-*/*_i_qa_*val*/*_p.json")]
for f in sorted(fs):
    d=json.load(open(f)); modes=Counter(x["validation_mode"] for x in d)
    day=f.split('/')[-3]; n=f.split('/')[-2]
    lg=glob.glob(T0+f"logs_inference/{day}/{n[:6]}*.log"); h=open(lg[0],errors="ignore").read() if lg else ""
    m=re.search(r"checkpoints/(\S+?\.pt)",h[:8000])
    print(day,n[:6],n[-30:],dict(modes),"|",m.group(1)[:75] if m else "?","|",Counter(x["dataset_type"] for x in d if x["dataset_type"] in TASKS and x["validation_mode"]=="flipped"))
