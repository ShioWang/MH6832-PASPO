"""Compute paired metrics from the saved weights and the original return matrices."""
import numpy as np,csv,json,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
pkg=here.parent/'Teammate_Code_2026-12-15/Groupwork_Code'
def write(name,rows):
    with (here/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
summary=[];episodes=[];differences=[];archive_diag=[]
for study,loc,source in [('original','raw',pkg/'stress_data/paths.npz'),('fresh','raw_fresh',here/'paths_20261215.npz')]:
    paths=np.load(source,allow_pickle=False)
    for seed in [1,2]:
        ar=read(pkg/f'stress_results/eval_paspo_s{seed}.csv')
        for k in [1.,1.5]:
            ident=f's{seed}_v{k:g}'
            d=np.load(here/loc/(ident+'.npz'),allow_pickle=False)
            meta=json.loads((here/loc/(ident+'.json')).read_text())
            assert meta['market']==hashlib.sha256(source.read_bytes()).hexdigest() and meta['seed']==seed and meta['vol']==k
            a=d['actions']
            assert a.shape==(2,200,13,13) and np.isfinite(a).all()
            assert np.max(abs(a.sum(-1)-1))<1e-3 and a.min()>-1e-3
            R=np.pad(paths[f'returns_k{k:g}'][:,1:],((0,0),(0,0),(1,0)))
            g=(a*R).sum(-1)-np.maximum(-a,0).sum(-1)*.03/12
            wealth=np.concatenate([np.ones((2,200,1)),(1+g).cumprod(-1)],-1)
            cum=wealth[:,:,-1]-1
            dd=(1-wealth/np.maximum.accumulate(wealth,-1)).max(-1)
            w=a*(1+R);w/=w.sum(-1,keepdims=True)
            pre=np.roll(w,1,axis=2);pre[:,:,0]=np.eye(13)[0]
            turn=np.abs(a-pre).sum(-1).mean(-1)
            v=(a@d['A'].T-d['b']).max(-1).clip(min=0)
            fail=d['failed']
            assert set(map(tuple,np.argwhere((v>.001)|(fail>0))))=={(z['rule'],z['path_id'],z['step']-1) for z in meta['failures']}
            if study=='original':
                T=sorted([q for q in ar if q['explore']=='False' and float(q['vol_scale'])==k],key=lambda q:int(q['path_id']))
                assert len(T)==200
                err=abs(g[0].sum(-1)-np.array([float(t['episode_reward']) for t in T]))
                print('archive',ident,'mean abs reward deviation',err.mean(),'max',err.max())
                for i,t in enumerate(T):
                    if int(t['steps_violating']) or v[0,i].max()>.001:
                        archive_diag.append(dict(seed=seed,vol=k,path=i,archive_max=t['max_violation'],local_max=v[0,i].max(),guard_max=v[1,i].max()))
            for j,name in enumerate(('original_mode','guard_mode')):
                key=dict(sample=study,seed=seed,vol=k,rule=name)
                summary.append(dict(**key,episodes=200,steps=2600,violations=int((v[j]>.001).sum()),violating_episodes=int((v[j].max(-1)>.001).sum()),max_residual=v[j].max(),failed_lp_calls=int(fail[j].sum()),steps_with_lp_failure=int((fail[j]>0).sum()),violations_with_lp_failure=int(((v[j]>.001)&(fail[j]>0)).sum()),reward=g[j].sum(-1).mean(),cum_return=cum[j].mean(),cvar05=np.sort(cum[j])[:10].mean(),drawdown=dd[j].mean(),turnover=turn[j].mean(),compute_s=d['secs'][j].sum(),max_budget_error=abs(a[j].sum(-1)-1).max(),min_weight=a[j].min()))
                for i in range(200):
                    episodes.append(dict(**key,path=i,reward=g[j,i].sum(),cum_return=cum[j,i],drawdown=dd[j,i],turnover=turn[j,i],violations=int((v[j,i]>.001).sum()),max_residual=v[j,i].max(),failed_lp_calls=fail[j,i].sum(),compute_s=d['secs'][j,i]))
            for i in range(200):
                differences.append(dict(sample=study,seed=seed,vol=k,path=i,reward_delta=g[1,i].sum()-g[0,i].sum(),cum_return_delta=cum[1,i]-cum[0,i],mean_weight_change=abs(a[1,i]-a[0,i]).sum(-1).mean()/2))
assert len(episodes)==3200
write('boundary_per_seed.csv',summary);write('boundary_episodes.csv',episodes);write('paired_changes.csv',differences);write('cross_platform.csv',archive_diag)
pooled=[]
for sample in ('original','fresh'):
    for vol in (1.,1.5,'all'):
        for rule in ('original_mode','guard_mode'):
            gs=[r for r in summary if r['sample']==sample and r['rule']==rule and (vol=='all' or r['vol']==vol)]
            q=dict(sample=sample,vol=vol,rule=rule)
            for key in list(gs[0])[4:]:
                op=sum if key in ['episodes','steps','violations','violating_episodes','failed_lp_calls','steps_with_lp_failure','violations_with_lp_failure','compute_s'] else max if key.startswith('max_') else min if key=='min_weight' else np.mean
                q[key]=op([a[key] for a in gs])
            pooled.append(q)
            print(sample,vol,rule,*(round(q[x],7) for x in ['violations','steps_with_lp_failure','failed_lp_calls','violations_with_lp_failure','max_residual','reward','cum_return','cvar05','turnover','drawdown','compute_s']))
write('boundary_summary.csv',pooled)
print('shared violation count',sum(float(r['archive_max'])>.001 and r['local_max']>.001 for r in archive_diag))
# Compare deterministic vs sampled on identical archived models and matched markets.
rules=[]; effects=[]
cols=['episode_reward','cum_return','cum_return_cvar05','max_drawdown','avg_turnover','violating_step_rate']
for m,n in [('paspo',2),('optlayer',3),('lagrange',3)]:
    for vol in (1.,1.5):
        for seed in range(1,n+1):
            R=read(pkg/f'stress_results/eval_{m}_s{seed}.csv')
            versions=[]
            for ex,count in [('False',1),('True',3)]:
                T=sorted([t for t in R if float(t['vol_scale'])==vol and t['explore']==ex],key=lambda r:(int(r['path_id']),int(r['repeat'])))
                assert [(int(t['path_id']),int(t['repeat'])) for t in T]==[(i,j)for i in range(200) for j in range(count)]
                a=lambda c:np.array([float(t[c]) for t in T])
                versions.append(dict(episode_reward=a('episode_reward').mean(),cum_return=a('cum_return').mean(),cum_return_cvar05=np.sort(a('cum_return'))[:count*10].mean(),max_drawdown=a('max_drawdown').mean(),avg_turnover=a('avg_turnover').mean(),violating_step_rate=a('steps_violating').sum()/a('steps').sum(),violations=int(a('steps_violating').sum()),steps=int(a('steps').sum())))
            effects.append(dict(method=m,vol=vol,seed=seed,**{c:versions[1][c]-versions[0][c] for c in cols}))
            for rule,vals in zip(['deterministic','stochastic'],versions):
                rules.append(dict(method=m,vol=vol,seed=seed,rule=rule,**vals))
write('action_rules_per_seed.csv',rules);write('sample_minus_deterministic.csv',effects)
joint=[]
for r in read(pkg.parent/'review/verified_data.csv'):
    if r['method']=='staticlp':continue
    group=[t for t in rules if t['method']==r['method'] and t['vol']==float(r['vol']) and t['rule']==r['action_rule']]
    for c in cols:np.testing.assert_allclose(np.mean([a[c] for a in group]),float(r[c]),atol=1e-10)
    assert sum(q['violations'] for q in group)==int(r['violating_steps'])
    joint.append(r)
write('action_rules_summary.csv',joint)

