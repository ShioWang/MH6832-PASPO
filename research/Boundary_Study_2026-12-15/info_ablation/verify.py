"""Feed every stored action back through the original market environment."""
from pathlib import Path
import sys,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.home()/'Projects/paspo/financial-markets-gym'))
from financial_markets_gym.envs.financial_markets_env import FinancialMarketsEnv,EnvModeTrajectory
class Fixed(FinancialMarketsEnv):
    def get_np_asset_return_data(self,np_array,trajectory_id,time_step):return self.path[None,time_step+1,:]
env=Fixed(seed=2,env_mode='TRAINING',env_mode_trajectory='NORMAL',include_cash_asset=True,include_unobservable_market_state_information_for_evaluation=False,data_set_name='model_parameter_data_set_G_markov_states_2_12')
market=np.load(here.parent/'paths_20261215.npz')
mx=0.;n=0
for f in sorted((here/'raw').glob('*.npz')):
    R=market['returns_k'+f.stem.split('_v')[-1]]
    d=np.load(f);a=d['actions'];m=d['metrics']
    for j in range(6):
        for i,env.path in enumerate(R):
            env.env_mode_trajectory=EnvModeTrajectory.NORMAL
            env.reset()
            env.env_mode_trajectory=EnvModeTrajectory.PRESAMPLED
            env.current_sampled_output=np.r_[0.,env.path[0]]
            ret=0.
            for t,act in enumerate(a[j,i]):
                obs,g,done,_=env.step(act)
                ret+=g
                assert done==(t==12)
            mx=max(mx,abs(ret-m[j,i,0]),abs(obs[0]/100-1-m[j,i,1]))
            n+=1
    print(f.stem,n,mx,flush=True)
assert mx<1e-8 and n==9600

