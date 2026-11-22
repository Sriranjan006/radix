"""Model-based parallel speedup (Eq. (5) of the paper) for the benchmark inputs
at n = 5e5 and the Linux file sizes. Writes tables/parallel.tex. Needs code.py
and linux_v6.6_file_sizes.txt in this folder."""
import math, json, heapq, importlib.util
spec=importlib.util.spec_from_file_location('bench',__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'code.py')); B=importlib.util.module_from_spec(spec); spec.loader.exec_module(B)
H=0.66
def works(data,d):
    g={}
    for v in data:
        if v: g.setdefault(v.bit_length(),[]).append(v)
    return [len(l)*math.ceil((b-1)/d) for b,l in g.items() if len(l)>1 and min(l)!=max(l)], len(data)
def lpt(ws,P):
    loads=[0]*P
    for w in sorted(ws,reverse=True):
        i=loads.index(min(loads)); loads[i]+=w
    return max(loads)
def speed(ws,n,P,par_group=False):
    m=sum(ws)/n; hp=H/P if par_group else H
    L=lpt(ws,P)/n if P<10**6 else (max(ws)/n if ws else 0)
    return (m+H)/(hp+L)
RANGES=[(0,255),(0,100000),(0,1000000),(100000,1000000)]
PATS=['random','sorted','reverse','duplicates','skewed','narrow_range']
res={}
n=500000
for lo,hi in RANGES:
    for p in PATS:
        data=B.make_input(n,lo,hi,p,B.config_rng(n,lo,hi,p))
        for d in (1,3):
            ws,_=works(data,d)
            res[(lo,hi,p,d)]=dict(S2=speed(ws,n,2),S4=speed(ws,n,4),S8=speed(ws,n,8),Sinf=speed(ws,n,10**9),
                                 share=max(ws)/sum(ws) if ws else 1, S8pg=speed(ws,n,8,True), g=len(ws))
sizes=[int(x) for x in open('linux_v6.6_file_sizes.txt')]
cs={}
for d in (1,3):
    ws,nn=works(sizes,d)
    cs[d]=dict(S2=speed(ws,nn,2),S4=speed(ws,nn,4),S8=speed(ws,nn,8),Sinf=speed(ws,nn,10**9),share=max(ws)/sum(ws),S8pg=speed(ws,nn,8,True),g=len(ws))
for k,v in res.items(): print(k,{a:round(b,2) for a,b in v.items()})
print('case',{d:{a:round(b,2) for a,b in v.items()} for d,v in cs.items()})
json.dump({'bench':{str(k):v for k,v in res.items()},'case':cs},open('parallel.json','w'),indent=1)

def ne(data): return len({v.bit_length() for v in data if v})
rows=[]
def row(label,data,d,nn):
    ws,_=works(data,d)
    vals=[speed(ws,nn,2),speed(ws,nn,4),speed(ws,nn,8),speed(ws,nn,8,True)]
    sh=100*max(ws)/sum(ws) if ws else 100.0
    rows.append(f"{label} & {d} & {ne(data)} & {sh:.0f} & "+" & ".join(f"{v:.2f}" for v in vals)+r" \\")
sel=[('random, $[0,10^6]$',0,1000000,'random'),('random, $[0,255]$',0,255,'random'),('skewed, $[0,255]$',0,255,'skewed'),
     ('skewed, $[0,10^6]$',0,1000000,'skewed'),('duplicates, $[0,10^5]$',0,100000,'duplicates'),('narrow, $[0,10^6]$',0,1000000,'narrow_range'),
     ('narrow, $[10^5,10^6]$\\textsuperscript{\\dag}',100000,1000000,'narrow_range')]
for lab,lo,hi,p in sel:
    row(lab,B.make_input(n,lo,hi,p,B.config_rng(n,lo,hi,p)),3,n)
rows.append(r'\midrule')
row('Linux v6.6 file sizes',sizes,1,len(sizes)); row('Linux v6.6 file sizes',sizes,3,len(sizes))
import os; os.makedirs('tables',exist_ok=True)
open('tables/parallel.tex','w').write('\n'.join(rows)+'\n')
print('\n'.join(rows))
