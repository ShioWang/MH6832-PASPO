from pathlib import Path
import numpy as np
from scipy.optimize import linprog
import json,csv,collections,math
here=Path(__file__).resolve().parent
pkg=here.parent/'Groupwork_Code'
sr=pkg/'stress_results'
old=here.parents[1]/'Teammate_Code_2026-12-12/NTU-MH6832-GroupWork/paspo_windows'
for key in ['src','run_config','training_logs']:
    base=old/('.logging' if key=='training_logs' else key)
    fs=[f for f in (pkg/key).rglob('*') if f.is_file()]
    for f in fs:
        f0=base/f.relative_to(pkg/key)
        assert f.read_bytes()==f0.read_bytes() or (f.suffix in ['.py','.yaml'] and f.read_text()==f0.read_text()), f
    print(key,len(fs),'matched')
h=json.loads(next(pkg.glob('financial-markets-gym/**/model_parameter_data_set_G_markov_states_2_12.json')).read_text())
mu,cov,P,p0=[np.array(h['model.'+k+'_']) for k in ('means','covars','transmat','startprob')]
x=np.load(pkg/'stress_data/paths.npz',allow_pickle=False)
rng=np.random.default_rng(20261214)
s=np.zeros((200,14),int);s[:,0]=rng.choice(2,200,p=p0)
for j in range(1,14): s[:,j]=(rng.random(200)>P[s[:,j-1],0])
np.testing.assert_array_equal(s,x['states'])
z=rng.standard_normal((200,14,12)); np.testing.assert_array_equal(z,x['z'])
for k in [1.,1.5]:
    ret=mu[s]+k*(np.linalg.cholesky(cov)[s]@z[...,None])[...,0]
    np.testing.assert_allclose(ret,x[f'returns_k{k:g}'],atol=1e-12)
print('Market paths OK')
def read(f):
    with f.open() as fh:return list(csv.DictReader(fh))
def write(name,rows):
    with (here/name).open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
groups=collections.defaultdict(list)
rows=[r for f in sorted(sr.glob('eval_*.csv')) for r in read(f)]
assert len(rows)==13200
for r in rows:
    k=(r['method'],int(r['train_seed']),float(r['vol_scale']),r['explore']=='True')
    assert int(r['steps'])==13 and (float(r['max_violation'])>1e-3)==(int(r['steps_violating'])>0)
    groups[k].append(r)
assert len(groups)==34
def stats(R):
    get=lambda col:np.array([float(r[col]) for r in R])
    ret=get('cum_return')
    return dict(episode_reward=get('episode_reward').mean(),cum_return=ret.mean(),cum_return_cvar05=np.sort(ret)[:len(R)//20].mean(),cum_return_p05=np.quantile(ret,.05),max_drawdown=get('max_drawdown').mean(),avg_turnover=get('avg_turnover').mean(),violating_step_rate=get('steps_violating').sum()/get('steps').sum(),max_violation=get('max_violation').max())
for (m,t,k,ex),R in groups.items():
    assert sorted((int(r['path_id']),int(r['repeat'])) for r in R)==[(i,j) for i in range(200) for j in range(3 if ex else 1)]
    if m=='staticlp':
        pi=np.array([P[1,0],P[0,1]])/(P[1,0]+P[0,1])
        ab=np.load(here.parents[1]/'Matched_Evaluation_2026-12-13/results/paspo_s1.npz',allow_pickle=False)
        lp=linprog(-np.r_[0.,pi@mu],A_ub=ab['A'],b_ub=ab['b'],A_eq=np.ones((1,13)),b_eq=[1],bounds=(0,1),method='highs')
        assert lp.success
        rr=x[f'returns_k{k:g}'][:,1:]@lp.x[1:]
        for row in R:
            g=rr[int(row['path_id'])]
            np.testing.assert_allclose([sum(g),np.prod(1+g)-1],[float(row['episode_reward']),float(row['cum_return'])],atol=1e-8)
out=[]
for r in read(sr/'summary/table_main.csv'):
    m,k,ex=r['method'],float(r['vol_scale']),r['action_rule']=='stochastic'
    arr=[R for (method,seed,v,a),R in groups.items() if (method,v,a)==(m,k,ex)]
    per=[stats(g) for g in arr]
    assert len(arr)==int(r['n_models'])
    aggregate={key:np.mean([p[key] for p in per]) for key in per[0]}
    for name,value in aggregate.items():np.testing.assert_allclose(value,float(r[name]),atol=1e-10)
    allrows=sum(arr,[])
    d=dict(method=m,vol=k,action_rule=r['action_rule'],episodes=len(allrows),**{key:v for key,v in aggregate.items() if key!='max_violation'},violating_steps=sum(int(g['steps_violating'])for g in allrows),total_steps=len(allrows)*13,global_max_violation=max(p['max_violation'] for p in per),mean_of_seed_max=aggregate['max_violation'])
    out.append(d)
    print(m,k,r['action_rule'],*(round(d[f],5) for f in ('episode_reward','cum_return_cvar05','avg_turnover','violating_step_rate','global_max_violation')),d['violating_steps'])
write('verified_data.csv',out)
write('paspo_exceptions.csv',[r for r in rows if r['method']=='paspo' and int(r['steps_violating'])])
rng=np.random.default_rng(0)
pairs=[]
for r in read(sr/'summary/table_paired_paspo_vs_optlayer.csv'):
    t,k,e=int(r['train_seed']),float(r['vol_scale']),r['action_rule']=='stochastic'
    def ret(m):
        ordered=sorted(groups[m,t,k,e],key=lambda r:(int(r['path_id']),int(r['repeat'])))
        return np.array([float(o['episode_reward']) for o in ordered]).reshape(200,-1).mean(1)
    diff=ret('paspo')-ret('optlayer')
    lo,hi=np.quantile(rng.choice(diff,(2000,200)).mean(1),[.025,.975])
    np.testing.assert_allclose([diff.mean(),lo,hi,(diff>0).mean()],[float(r[c]) for c in ['mean_diff_episode_reward','ci95_low','ci95_high','share_paths_paspo_better']],atol=1e-10)
    pairs.append(dict(seed=t,vol=k,action_rule=r['action_rule'],reward_diff=diff.mean(),ci95_low=lo,ci95_high=hi,paspo_win_rate=(diff>0).mean()))
assert len(pairs)==8
write('verified_pairs.csv',pairs)
print('Matched main and all paired comparisons. Static LP 400 episodes independently confirmed.')

