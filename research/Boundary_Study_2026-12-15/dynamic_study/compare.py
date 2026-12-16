"""Compare frozen deterministic policies with constant and calendar-only target portfolios."""
from pathlib import Path
import numpy as np,csv,json
from scipy.optimize import linprog
here=Path(__file__).resolve().parent
base=here.parent
pkg=base.parent/'Teammate_Code_2026-12-15/Groupwork_Code'
def load(p):
    with p.open() as f:return list(csv.DictReader(f))
def save(name,rows):
    with (here/name).open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
params=json.loads(next(pkg.glob('financial-markets-gym/**/model_parameter_data_set_G_markov_states_2_12.json')).read_text())
P=np.array(params['model.transmat_']);pi=np.array([P[1,0],P[0,1]])/(P[1,0]+P[0,1])
market=np.load(base/'paths_20261215.npz')
tab=[];result=[];contrasts=[];targetrows=[];checks=[]
A,b=[np.load(base/'raw/s1_v1.npz')[x]for x in ('A','b')]
lp=linprog(-np.r_[0.,pi@np.array(params['model.means_'])],A_ub=A,b_ub=b,A_eq=np.ones((1,13)),b_eq=[1],bounds=(0,1),method='highs')
assert lp.success
rng=np.random.default_rng(635)
idx=rng.integers(0,200,(10000,200))
def measure(a,r,m,s,vol,rule):
    a=np.broadcast_to(a,r.shape)
    assert np.isfinite(a).all() and abs(a.sum(-1)-1).max()<.001
    g=(a*r).sum(-1)-np.maximum(-a,0).sum(-1)*.03/12
    nav=np.c_[np.ones(200),(1+g).cumprod(1)]
    cum=nav[:,-1]-1
    drift=a*(1+r);drift/=drift.sum(-1,keepdims=True)
    frac=np.abs(a[:,1:]-drift[:,:-1]).sum(-1)/2
    row=dict(method=m,vol=vol,seed=s,rule=rule,cum=cum.mean(),reward=g.sum(1).mean(),tail=np.sort(cum)[:10].mean(),turn=frac.mean(),mdd=(1-nav/np.maximum.accumulate(nav,axis=1)).max(1).mean(),linear_exceed=int(((a@A.T-b)>.001).any(-1).sum()),negative_steps=int((a.min(-1)<-.001).sum()),min_weight=a.min())
    assert row['linear_exceed']==0
    if rule!='dynamic': assert a.min()>=-1e-7
    if m=='PASPO' and rule!='calendar':
        q=next(q for q in load(base/'dynamic_value_per_seed.csv') if float(q['vol'])==vol and q['rule']==rule and int(q['seed'])==s)
        np.testing.assert_allclose([row[x] for x in ['cum','reward','tail','turn']],[float(q[x]) for x in ['cum','reward','tail','one_way_turn_ex_initial']],atol=1e-9)
    if m=='OptLayer' and rule=='dynamic':
        np.testing.assert_allclose(g.sum(1),np.load(here/f'opt_test_{s}_{vol}.npz')['rewards'],atol=1e-9)
    tab.append(row)
    return cum
for m in ['PASPO','OptLayer','StaticLP']:
    seeds=[1,2] if m!='StaticLP' else [0]
    for v in (1,1.5):
        r=np.pad(market[f'returns_k{v}'][:,1:],((0,0),(0,0),(1,0)))
        ds={'fixed':[],'calendar':[]}
        for s in seeds:
            if m=='StaticLP':
                measure(lp.x,r,m,s,v,'fixed');continue
            if m=='PASPO':
                cal=np.load(base/f'raw/s{s}_v1.npz')['actions'][1]
                act=np.load(base/f'raw_fresh/s{s}_v{v}.npz')['actions'][1]
            else:
                cal=np.load(here/f'opt_calibration_{s}_1.npz')['actions']
                act=np.load(here/f'opt_test_{s}_{v}.npz')['actions']
            dyn=measure(act,r,m,s,v,'dynamic')
            for rule,w in [('fixed',cal.mean((0,1))),('calendar',cal.mean(0))]:
                w=w/w.sum(-1,keepdims=True)
                if v==1:
                    for n,ww in enumerate(np.atleast_2d(w)):
                        targetrows.append(dict(method=m,seed=s,rule=rule,period=n+1 if rule=='calendar' else 'all',**{f'w{i}':u for i,u in enumerate(ww)}))
                ctl=measure(w,r,m,s,v,rule)
                ds[rule].append(dyn-ctl)
                for pid in range(len(ctl)):
                    checks.append(dict(method=m,seed=s,vol=v,control=rule,path=pid,dynamic=dyn[pid],comparator=ctl[pid],delta=dyn[pid]-ctl[pid]))
        for rule in ['dynamic','fixed','calendar']:
            rows=[t for t in tab if t['method']==m and t['vol']==v and t['rule']==rule]
            if not rows: continue
            row=dict(method=m,vol=v,rule=rule,**{x:np.mean([t[x]for t in rows])for x in ['cum','reward','tail','turn','mdd']},linear_exceed=sum(t['linear_exceed']for t in rows),negative_steps=sum(t['negative_steps']for t in rows))
            result.append(row)
            print(m,v,rule,*(round(100*row[x],3)for x in ['cum','tail','turn']),row['negative_steps'])
        if m!='StaticLP':
            for rule,arr in ds.items():
                d=np.mean(arr,0)
                lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
                row=dict(method=m,vol=v,control=rule,dynamic_minus_control=d.mean(),ci_low=lo,ci_high=hi,win_share=(d>0).mean(),seed1=arr[0].mean(),seed2=arr[1].mean())
                contrasts.append(row)
                print(rule,*(round(row[x]*100,3) for x in list(row)[3:]))
save('summary.csv',result);save('per_seed.csv',tab);save('contrasts.csv',contrasts);save('paired_paths.csv',checks);save('control_weights.csv',targetrows)

