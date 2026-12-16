"""Verify full saved rollouts with the original finance environment, using archived actions only."""
import csv,sys,json
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
pkg=here.parent/'Teammate_Code_2026-12-15/Groupwork_Code'
sys.path.insert(0,str(Path.home()/'Projects/paspo/financial-markets-gym'))
from financial_markets_gym.envs.financial_markets_env import FinancialMarketsEnv,EnvModeTrajectory
class Fixed(FinancialMarketsEnv):
    def get_np_asset_return_data(self,np_array,trajectory_id,time_step):
        return self.p[None,time_step+1,:]
env=Fixed(seed=2,env_mode='TRAINING',env_mode_trajectory='NORMAL',include_cash_asset=True,include_unobservable_market_state_information_for_evaluation=False,data_set_name='model_parameter_data_set_G_markov_states_2_12')
rows=list(csv.DictReader(open(here/'boundary_episodes.csv')))
assert len(rows)==3200
i=0;mx=0.
for label,loc,src in [('original','raw',pkg/'stress_data/paths.npz'),('fresh','raw_fresh',here/'paths_20261215.npz')]:
    data=np.load(src)
    for seed in (1,2):
        for v in (1.,1.5):
            f=np.load(here/loc/f's{seed}_v{v:g}.npz')
            a=f['actions'];A=f['A'];b=f['b']
            for j,rule in enumerate(('original_mode','guard_mode')):
                for pid,env.p in enumerate(data[f'returns_k{v:g}']):
                    env.env_mode_trajectory=EnvModeTrajectory.NORMAL
                    env.reset();env.env_mode_trajectory=EnvModeTrajectory.PRESAMPLED
                    env.current_sampled_output=np.r_[0.,env.p[0]]
                    r=rows[i]; i+=1
                    assert (r['sample'],int(r['seed']),float(r['vol']),r['rule'],int(r['path']))==(label,seed,v,rule,pid)
                    g=dd=turn=bad=0;peak=100.
                    for t,action in enumerate(a[j,pid]):
                        bad+=int(np.any(A@action>b+.001))
                        turn+=abs(action-env.current_state_portfolio_allocation).sum()/13.
                        o,reward,done,_=env.step(action)
                        assert done==(t==12)
                        g+=reward;peak=max(peak,o[0]);dd=max(dd,1-o[0]/peak)
                    mx=max(mx,max(abs(x-float(r[name]))for name,x in zip(['reward','cum_return','drawdown','turnover','violations'],[g,o[0]/100-1,dd,turn,bad])))
assert i==3200 and mx<1e-8,(i,mx)
print(i,'episodes checked with original env. Maximum discrepancy:',mx)
