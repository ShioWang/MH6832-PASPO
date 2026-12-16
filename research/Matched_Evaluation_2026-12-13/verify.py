"""Independent checks against original market CSV plus two-seed summary."""
from pathlib import Path
import numpy as np
import csv
root=Path(__file__).resolve().parent/'results'
datafile=Path.home()/'Projects/paspo/financial-markets-gym/financial_markets_gym/envs/models/predetermined_trajectories_data_set_G_markov_states_2_12.csv'
data=np.loadtxt(datafile,delimiter=',',skiprows=1)
m=np.zeros((13,200,13))
for t in range(13):
    rows=data[(data[:,1]==t)&(data[:,0]<200)]
    assert len(rows)==200 and len(set(rows[:,0]))==200
    m[t,rows[:,0].astype(int),1:]=rows[:,2:]
with (root/'per_path.csv').open() as f:
    paths={(x['method'],int(x['seed']),int(x['path'])):x for x in csv.DictReader(f)}
assert len(paths)==1600
initial=None
summaries=[]
for method,seeds in [('paspo',[1,2]),('optlayer',[1,2,3]),('lagrange',[1,2,3])]:
    common=[]
    for seed in seeds:
        with np.load(root/f'{method}_s{seed}.npz',allow_pickle=False) as z:
            if initial is None: initial=z['initial_obs']
            np.testing.assert_array_equal(initial,z['initial_obs'])
            x=z['actions']
            assert x.shape==(13,200,13) and np.isfinite(x).all()
            np.testing.assert_allclose(x.sum(2),1,atol=1e-3)
            assert x.min()>-1e-3
            violation=((x@z['A'].T-z['b'])>1e-3).any(2)
            np.testing.assert_array_equal(violation,z['violation'])
            returns=(x*m).sum(2)-np.maximum(-x,0).sum(2)*0.03/12
            np.testing.assert_allclose(returns,z['rewards'],atol=1e-7)
            drift=x*(1+m)
            drift/=drift.sum(2,keepdims=True)
            previous=np.concatenate([initial[None,:,1:14],drift[:-1]],axis=0)
            change=np.abs(x-previous)
            turnover=change.sum(2)/2
            np.testing.assert_allclose(turnover,z['turnover'],atol=1e-7)
            volume=change[:,:,1:].sum(2)
            np.testing.assert_allclose(volume,z['noncash_volume'],atol=1e-7)
            for i in range(200):
                row=paths[method,seed,i]
                assert abs(float(row['reward'])-returns[:,i].sum())<1e-6
                assert int(row['violating_actions'])==violation[:,i].sum()
            if seed in (1,2):
                common.append([returns.sum(0).mean(),turnover[1:].mean(),violation.sum(0).mean(),
                               volume.sum(0).mean(),int(violation.sum())])
    r,tr,v,vol,_=np.mean(common,axis=0)
    summaries.append(dict(method=method,seeds='1 and 2',episodes=400,actions=5200,episode_reward=r,
                          turnover_excluding_initial=tr,violations_per_episode=v,violating_actions=int(sum(x[-1] for x in common)),
                          noncash_volume_including_initial=vol))
with (root/'matched_summary.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(summaries[0]))
    writer.writeheader()
    writer.writerows(summaries)
print('Independent check passed on 8 checkpoints, 1600 episodes, 20800 actions.')
for r in summaries: print(r)
