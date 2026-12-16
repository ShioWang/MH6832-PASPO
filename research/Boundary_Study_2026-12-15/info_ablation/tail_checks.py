import numpy as np,csv
from pathlib import Path
here=Path(__file__).resolve().parent
idx=np.random.default_rng(6802).integers(0,200,(10000,200))
out=[]
for m in ('paspo','optlayer'):
    for v in (1,1.5):
        bs=[];emp=[]
        for s in (1,2):
            a=np.load(here/'raw'/f'{m}_s{s}_v{v}.npz')['metrics'][:3,:,1]
            bs.append(np.partition(a[:,idx],9,axis=-1)[:,:,:10].mean(-1))
            emp.append(np.sort(a,axis=-1)[:,:10].mean(-1))
        for j,name in [(1,'zero'),(2,'mean')]:
            d=np.array(emp)[:,0]-np.array(emp)[:,j]
            z=np.mean(bs,axis=0)
            lo,hi=np.quantile(z[0]-z[j],[.025,.975])
            print(m,v,name,*[round(q*100,3)for q in (d.mean(),lo,hi,*d)])
            out.append(dict(method=m,vol=v,true_minus=name,tail_difference=d.mean(),low=lo,high=hi,seed1=d[0],seed2=d[1]))
with (here/'tail_checks.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
