"""Verify allocations, market timing and all episodes with the author's environment."""
import csv,os,sys,json,time,hashlib
from pathlib import Path
import numpy as np
from datetime import datetime,timezone
from run import here,raw,base,pkg,sha
sys.path.insert(0,str(Path(os.environ.get('PASPO_ROOT',Path.home()/'Projects/paspo'))/'financial-markets-gym'))
from financial_markets_gym.envs.financial_markets_env import FinancialMarketsEnv,EnvModeTrajectory
class Replay(FinancialMarketsEnv):
    def get_np_asset_return_data(self,np_array,trajectory_id,time_step):
        return self.path[None,time_step+1,:]
def main():
    previous=json.loads((here/'manifest.json').read_text())
    assert sha(raw/'market.npz') in previous['inputs'].values()
    market=np.load(raw/'market.npz'); states=market['states'];z=market['z']
    d=json.loads(next(pkg.glob('financial-markets-gym/**/model_parameter_data_set_G_markov_states_2_12.json')).read_text())
    mu,cov,P,p0=[np.array(d['model.'+k+'_']) for k in ('means','covars','transmat','startprob')]
    assert states.shape==(400,14) and z.shape==(400,14,12)
    rng=np.random.default_rng(68321503)
    np.testing.assert_array_equal(states[:,0],rng.choice(2,400,p=p0))
    for t in range(1,14):
        v=rng.random(400)
        np.testing.assert_array_equal(states[:,t],(v[:,None]>P[states[:,t-1]].cumsum(1)).sum(1))
    np.testing.assert_array_equal(z,rng.standard_normal(z.shape))
    for k in (1,1.5):
        np.testing.assert_allclose(market[f'k{k}'],mu[states]+k*(np.linalg.cholesky(cov)[states]@z[...,None])[...,0],rtol=0,atol=1e-12)
    results=[];largest=0.;anchors=np.load(raw/'anchors.npy')
    for bp in [0,10]:
        env=Replay(seed=2,env_mode='TRAINING',env_mode_trajectory='NORMAL',include_cash_asset=True,include_unobservable_market_state_information_for_evaluation=False,one_sided_spread_fee=bp/1e4,data_set_name='model_parameter_data_set_G_markov_states_2_12')
        for s in (1,2):
            for v in (1,1.5):
                first=None
                for pct in (0,25,50,75,100):
                    name=f's{s}_v{v}_bp{bp}_a{pct}'
                    f=raw/(name+'.npz')
                    while not f.exists() or time.time()-f.stat().st_mtime<0.3:
                        if (here/'run.log').is_file() and 'Traceback' in (here/'run.log').read_text():raise RuntimeError('see run.log')
                        time.sleep(1)
                    d=np.load(f);x=d['executed'];y=d['proposal'];g=d['gain'];fees=d['fees'];a=pct/100
                    assert x.shape==(400,13,13) and y.shape==x.shape and g.shape==(400,13)
                    np.testing.assert_allclose(x,anchors[s-1]+a*(y-anchors[s-1]),atol=1e-12,rtol=0)
                    if pct:
                        if first is None:first=y[:,0]
                        np.testing.assert_allclose(y[:,0],first,atol=1e-10,rtol=0)
                        if bp:
                            prior=np.load(raw/(name.replace('bp10','bp0')+'.npz'))['executed']
                            np.testing.assert_allclose(prior[:,0],x[:,0],atol=1e-10,rtol=0)
                    mx=0.
                    for i,env.path in enumerate(market[f'k{v}']):
                        env.env_mode_trajectory=EnvModeTrajectory.NORMAL
                        env.reset();env.env_mode_trajectory=EnvModeTrajectory.PRESAMPLED
                        env.current_sampled_output=np.r_[0.,env.path[0]]
                        nav=100.
                        for t,action in enumerate(x[i]):
                            change=action[1:]-env.current_state_portfolio_allocation[1:]
                            cost=np.abs(change).sum()*bp/1e4
                            obs,reward,done,_=env.step(action)
                            nav*=1+g[i,t]
                            assert done==(t==12)
                            mx=max(mx,abs(reward-g[i,t]),abs(nav-obs[0])/100,abs(fees[i,t]-cost))
                    assert mx<1e-9
                    largest=max(largest,mx)
                    results.append(dict(group=name,episodes=len(x),max_error=mx,sha256=sha(f)))
                    print(datetime.now(timezone.utc).isoformat(),name,len(x),mx,flush=True)
    assert len(results)==40
    with (here/'results/verification.csv').open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    print('PASS',len(results)*400,'episodes, maximum absolute discrepancy',largest)
if __name__=='__main__':main()
