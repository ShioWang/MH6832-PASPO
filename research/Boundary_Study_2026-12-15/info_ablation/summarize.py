"""Verify path matching, reprice the actions, export all ablations (no best-run selection)."""
from pathlib import Path
import numpy as np, csv,hashlib
here=Path(__file__).resolve().parent
base=here.parent
pkg=base.parent/'Teammate_Code_2026-12-15/Groupwork_Code'
market=base/'paths_20261215.npz'
cal=np.load(pkg/'stress_data/paths.npz')['returns_k1'][:,:13]
def save(name,rows):
    with (here/name).open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader();wr.writerows(rows)
def stats(a,r,A,b):
    assert np.isfinite(a).all() and abs(a.sum(-1)-1).max()<.001
    g=(a*r).sum(-1)-np.maximum(-a,0).sum(-1)*(.03/12)
    wealth=np.c_[np.ones(len(a)),(1+g).cumprod(1)]
    drift=a*(1+r);drift/=drift.sum(-1,keepdims=True)
    return dict(cum=wealth[:,-1]-1,reward=g.sum(-1),mdd=(1-wealth/np.maximum.accumulate(wealth,axis=1)).max(1),turn=(abs(a[:,1:]-drift[:,:-1]).sum(2)/2).mean(1),linear_steps=((a@A.T-b)>.001).any(-1).sum(1),negative_steps=(a.min(-1)<-.001).sum(1))
rng=np.random.default_rng(6802)
ix=rng.integers(0,200,(10000,200))
per=[];summary=[];pairs=[];episodes=[];donors=None;largest=0
for m in ('paspo','optlayer'):
    for v in (1,1.5):
        obs=np.load(market)[f'returns_k{v}']
        r=np.pad(obs[:,1:],((0,0),(0,0),(1,0)))
        vectors={}
        for seed in (1,2):
            d=np.load(here/'raw'/f'{m}_s{seed}_v{v}.npz',allow_pickle=False)
            assert str(d['path_hash'])==hashlib.sha256(market.read_bytes()).hexdigest()
            if donors is None:donors=d['donors']
            np.testing.assert_array_equal(donors,d['donors'])
            for p in donors:
                assert (p!=np.arange(200)).all() and np.array_equal(np.sort(p),np.arange(200))
            np.testing.assert_allclose(d['means'],cal.mean((0,1)))
            a=d['actions'];assert a.shape==(6,200,13,13)
            ref=(np.load(base/f'raw_fresh/s{seed}_v{v}.npz')['actions'][1] if m=='paspo' else np.load(base/f'dynamic_study/opt_test_{seed}_{v}.npz')['actions'])
            np.testing.assert_allclose(a[0],ref,atol=1e-8,rtol=0)
            # At step 1, all portfolios and wealth are identical. Changing only the signal
            # must reproduce the donor's first action; constant signals must be path invariant.
            for j,p in enumerate(donors):np.testing.assert_allclose(a[j+3,:,0],a[0,p,0],atol=1e-8,rtol=0)
            for j in (1,2):assert np.max(abs(a[j,:,0]-a[j,0,0]))<1e-8
            for j,name in enumerate(d['labels'].tolist()):
                g=stats(a[j],r,d['A'],d['b'])
                check=np.stack((g['reward'],g['cum']),1)
                largest=max(largest,float(np.max(abs(check-d['metrics'][j]))))
                np.testing.assert_allclose(check,d['metrics'][j],atol=1e-10,rtol=0)
                g['change0']=abs(a[j,:,0]-a[0,:,0]).sum(-1)/2
                g['change']=abs(a[j]-a[0]).sum(-1).mean(-1)/2
                key=dict(method=m,vol=v,seed=seed,signal=name)
                per.append(dict(**key,**{c:float(z.mean()) for c,z in g.items() if not c.endswith('_steps')},tail=float(np.sort(g['cum'])[:10].mean()),linear_steps=int(g['linear_steps'].sum()),negative_steps=int(g['negative_steps'].sum())))
                for i in range(200):episodes.append(dict(**key,path_id=i,donor=int(donors[j-3,i]) if j>=3 else '',**{c:z[i] for c,z in g.items()}))
                vectors[seed,name]=g['cum']
        for group,names in [('true',['true']),('shuffle',['shuffle1','shuffle2','shuffle3']),('zero',['zero']),('mean',['mean'])]:
            rr=[p for p in per if p['method']==m and p['vol']==v and p['signal'] in names]
            s=dict(method=m,vol=v,signal=group,episodes=len(rr)*200)
            for c in ('cum','reward','turn','mdd','tail','change0','change'):
                s[c]=np.mean([p[c] for p in rr])
            for c in ['linear_steps','negative_steps']:s[c]=sum(p[c]for p in rr)
            summary.append(s)
            print(m,v,group,*[round(s[x]*100,3) for x in ('cum','tail','turn','change0')],s['linear_steps'],s['negative_steps'])
            if group=='true':continue
            # Average over seeds and repeats WITHIN a path. Shuffles couple paths;
            # report across-permutation spread, no iid path CI for that contrast.
            dif=np.array([[vectors[seed,'true']-vectors[seed,n] for n in names]for seed in [1,2]])
            z=dif.mean((0,1));by_rep=dif.mean((0,2))
            lo,hi=np.quantile(z[ix].mean(1),[.025,.975]) if group!='shuffle' else ('','')
            pairs.append(dict(method=m,vol=v,true_minus=group,cum_diff=z.mean(),ci_low=lo,ci_high=hi,share_true_wins=(z>0).mean(),seed1=dif[0].mean(),seed2=dif[1].mean(),rep_min=by_rep.min(),rep_max=by_rep.max()))
assert len(episodes)==9600
print('checked',len(episodes),'max discrepancy',largest)
save('all_episodes.csv',episodes);save('per_seed.csv',per);save('summary.csv',summary);save('contrasts.csv',pairs)

