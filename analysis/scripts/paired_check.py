"""Compute percentage-point changes for Fig. 2 with a paired path bootstrap."""
import numpy as np, csv
from pathlib import Path
data=Path(__file__).resolve().parents[1]/'data'
folder=data/'episodes'
with (data/'stress_verified.csv').open() as f:
 rows=list(csv.DictReader(f))
B=10000
ids=np.random.default_rng(20261222).integers(0,200,(B,200))
out=[]
for rule,reps in [('stochastic',3),('deterministic',1)]:
 for m,seeds in [('paspo',2),('optlayer',3),('lagrange',3)]:
  arr=np.full((seeds,2,200,reps),np.nan)
  counts=[0,0]
  for s in range(seeds):
   with (folder/f'eval_{m}_s{s+1}.csv').open() as fp:
    for row in csv.DictReader(fp):
     if (row['explore']=='True') != (reps==3): continue
     v=[1.,1.5].index(float(row['vol_scale']))
     loc=(s,v,int(row['path_id']),int(row['repeat']))
     assert np.isnan(arr[loc]) and int(row['steps'])==13
     arr[loc]=100*float(row['cum_return'])
     counts[v]+=int(row['steps_violating'])
  assert np.isfinite(arr).all()
  def get(idx):
   # Path is the sampling unit. Retain all action repeats per resampled path.
   x=arr[:,:,idx,:].reshape(seeds,2,len(idx),200*reps)
   n=10*reps
   tail=np.partition(x,n-1,axis=-1)[:,:,:,:n].mean(axis=(0,3))
   return np.stack([x.mean(axis=(0,3)),tail])
  obs=get(np.arange(200)[None,:])[:,:,0]
  for v in range(2):
   chk=next(r for r in rows if r['method']==m and r['action_rule']==rule and float(r['vol'])==[1.,1.5][v])
   assert np.allclose(obs[:,v],[100*float(chk[k]) for k in ('cum_return','cum_return_cvar05')],rtol=0,atol=1e-9)
   assert int(chk['violating_steps'])==counts[v]
  res=np.concatenate([get(ids[i:i+100]) for i in range(0,B,100)],axis=2)
  for j,name in enumerate(['return','tail']):
   lo,hi=np.percentile(res[j,1]-res[j,0],[2.5,97.5])
   vals=(*obs[j],obs[j,1]-obs[j,0],lo,hi)
   print(m,rule,name,*[f'{z:.2f}' for z in vals])
   out.append([rule,m,name,*vals])
with (data/'paired_check.csv').open('w',newline='') as fp:
 w=csv.writer(fp);w.writerow(['rule','method','metric','base_pct','stress_pct','stress_minus_base_pp','lower95_pp','upper95_pp']);w.writerows(out)
