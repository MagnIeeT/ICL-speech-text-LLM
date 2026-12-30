import pickle,os,re,json,sys
import numpy as np
from collections import Counter,defaultdict
H=os.path.dirname(os.path.abspath(__file__)); C=pickle.load(open(H+"/cache.pkl","rb"))
D,PERM,GOLD,LAB,DEF,MAP=[C[k] for k in("D","PERM","GOLD","LAB","DEF","MAP")]
TASKS=["ravdess_song","skit_s2i","minds14_fr","minds14_ko"]; SH=dict(ravdess_song="rav",skit_s2i="skit",minds14_fr="fr",minds14_ko="ko")
CL={t:sorted(k for k in GOLD if k[0]==t) for t in TASKS}
ST=["base","IT","Sym","Flip"]; sd=lambda st:(1,) if st=="base" else (1,2,3)
def perm(bb,st,s,t): return {a.lower():b.lower() for a,b in PERM[(bb,st,s)][t][0].items()} # definition class -> name shown
def cls(k,x):
    e=D[k].get(x); return e and e.get("cls")
