"""Cross-check all OptLayer and matched controls using original financial environment."""
from pathlib import Path
import numpy as np,csv,sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.home()/'Projects/paspo/financial-markets-gym'))
from financial_markets_gym.envs.financial_markets_env import FinancialMarketsEnv,EnvModeTrajectory
class Fixed(FinancialMarketsEnv):
    def get_np_asset_return_data(self,np_array,trajectory_id,time_step):return self.p[None,time_step+1,:]
env=Fixed(seed=2,env_mode='TRAINING',env_mode_trajectory='NORMAL',include_cash_asset=True,include_unobservable_market_state_information_for_evaluation=False,data_set_name='model_parameter_data_set_G_markov_states_2_12')
paths=np.load(here.parent/'paths_20261215.npz')
def rows(f):
    with (here/f).open() as s:return list(csv.DictReader(s))
refs=rows('paired_paths.csv');targets=rows('control_weights.csv')
maximum=0.;n=0
for v in (1,1.5):
    for seed in (1,2):
        target=[r for r in targets if r['method']=='OptLayer' and int(r['seed'])==seed]
        dyn=np.load(here/f'opt_test_{seed}_{v}.npz')['actions']
        for rule in ['dynamic','fixed','calendar']:
            rr=[r for r in refs if float(r['vol'])==v and int(r['seed'])==seed and r['method']=='OptLayer' and r['control']==('fixed' if rule=='dynamic' else rule)]
            assert len(rr)==200
            if rule!='dynamic':
                w=np.array([[float(t[f'w{i}']) for i in range(13)] for t in target if t['rule']==rule])
                a=np.broadcast_to(w,dyn.shape)
            else:a=dyn
            for pid,env.p in enumerate(paths[f'returns_k{v}']):
                env.env_mode_trajectory=EnvModeTrajectory.NORMAL
                env.reset();env.env_mode_trajectory=EnvModeTrajectory.PRESAMPLED
                env.current_sampled_output=np.r_[0.,env.p[0]]
                for action in a[pid]: o,_,done,_=env.step(action)
                assert done and int(rr[pid]['path'])==pid
                maximum=max(maximum,abs(o[0]/100-1-float(rr[pid]['dynamic' if rule=='dynamic' else 'comparator'])))
                n+=1
assert n==2400 and maximum<1e-8,(n,maximum)
print(n,'OptLayer and comparator episodes verified, max absolute discrepancy',maximum)

