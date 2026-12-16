"""Exploratory test, zero fees. Fit only to the original normal scenarios; test on 20261215."""
import csv
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
src=np.load(root/'paths_20261215.npz',allow_pickle=False)
rng=np.random.default_rng(635)
idx=rng.integers(0,200,size=(10000,200))
out=[];summary=[]
with (root/'boundary_per_seed.csv').open() as f:reference=list(csv.DictReader(f))
def save(name,x):
    with (root/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=x[0].keys());w.writeheader();w.writerows(x)
def stats(a,r):
    assert a.min()>=-1e-6 and np.abs(a.sum(-1)-1).max()<1e-3
    assert (a@A.T-b).max()<=.001
    g=(a*r).sum(-1)
    cum=(1+g).prod(-1)-1
    drift=a*(1+r);drift/=drift.sum(-1,keepdims=True)
    turnover=abs(a[:,1:]-drift[:,:-1]).sum(-1).mean(1)/2
    return dict(reward=g.sum(1),cum=cum,turn=turnover)
for vol in (1.,1.5):
    r=np.pad(src[f'returns_k{vol:g}'][:,1:],((0,0),(0,0),(1,0)))
    changes=[]
    for seed in (1,2):
        calib=np.load(root/f'raw/s{seed}_v1.npz',allow_pickle=False)['actions'][1]
        w=calib.mean((0,1));w/=w.sum()
        data=np.load(root/f'raw_fresh/s{seed}_v{vol:g}.npz',allow_pickle=False)
        a,A,b=data['actions'][1],data['A'],data['b']
        fixed=stats(np.broadcast_to(w,a.shape),r);dyn=stats(a,r)
        ref=next(z for z in reference if z['sample']=='fresh' and z['rule']=='guard_mode' and int(z['seed'])==seed and float(z['vol'])==vol)
        np.testing.assert_allclose(dyn['cum'].mean(),float(ref['cum_return']),atol=1e-9)
        # Evaluate the same weight schedules on all other market paths, as a timing diagnostic.
        cross=(a.reshape(200,-1)@r.reshape(200,-1).T)
        np.testing.assert_allclose(cross.diagonal(),dyn['reward'],atol=1e-10)
        perm_reward=(cross.sum()-cross.trace())/(200*199)
        for name,v in [('dynamic',dyn),('fixed',fixed)]:
            out.append(dict(vol=vol,seed=seed,rule=name,reward=v['reward'].mean(),cum=v['cum'].mean(),tail=np.sort(v['cum'])[:10].mean(),one_way_turn_ex_initial=v['turn'].mean()))
        changes.append(dyn['cum']-fixed['cum'])
        print(vol,seed,'dynamic - other paths reward',round(dyn['reward'].mean()-perm_reward,5),'cum difference',round(changes[-1].mean(),5))
    d=np.mean(changes,axis=0)
    low,high=np.quantile(d[idx].mean(1),[.025,.975])
    agg=dict(vol=vol,difference=d.mean(),ci_low=low,ci_high=high,win_share=(d>0).mean())
    for key in ['reward','cum','tail','one_way_turn_ex_initial']:
        for option in ['dynamic','fixed']:
            agg[option+'_'+key]=np.mean([z[key] for z in out if z['vol']==vol and z['rule']==option])
    print(agg)
    summary.append(agg)
save('dynamic_value_per_seed.csv',out)
save('dynamic_value_summary.csv',summary)
