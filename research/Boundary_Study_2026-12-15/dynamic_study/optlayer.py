"""Replay project OptLayer deterministic rule, serially within each (seed, market) group."""
from pathlib import Path
import sys,os,csv
from concurrent.futures import ProcessPoolExecutor
for x in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[x]='1'
here=Path(__file__).resolve().parent
base=here.parent
pkg=base.parent/'Teammate_Code_2026-12-15/Groupwork_Code'
sys.path.insert(0,str(base.parent/'Matched_Evaluation_2026-12-13'))
def replay(args):
    seed,market=args
    import evaluate as e
    import numpy as np, torch
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    env=e.FinancialMarketsEnv(seed=2,env_mode='TRAINING',env_mode_trajectory='NORMAL',include_cash_asset=True,include_unobservable_market_state_information_for_evaluation=False,data_set_name='model_parameter_data_set_G_markov_states_2_12')
    A,b=e.load_polytope(13,'seed','rejection_sampling_fin_env',{'seed':2,'number_of_constraints':5})
    path=next((pkg/'training_logs').glob(f'optlayer_s{seed}_*/*/checkpoint_000293/checkpoint-293'))
    class Deterministic(e.TorchDirichletCustomStable):
        def sample(self):return self.deterministic_sample()
    e.TorchDirichletCustomStable=Deterministic
    _,sid,act=e.restore(path,env,A,b)
    assert sid==seed
    paths=np.load(pkg/'stress_data/paths.npz' if market=='calibration' else base/'paths_20261215.npz')
    for v in ([1] if market=='calibration' else [1,1.5]):
        a=np.zeros((200,13,13))
        rewards=[]
        for pid,R in enumerate(paths[f'returns_k{v}']):
            wealth=100.;w=np.eye(13)[0];g=0.
            for t in range(13):
                a[pid,t]=act(np.r_[wealth,w,0.,R[t]][None,:])[0]
                allocation=a[pid,t]
                returns=np.r_[0.,R[t+1]]
                reward=allocation@returns-np.maximum(-allocation,0).sum()*.03/12
                g+=reward
                w=allocation*(1+returns);w/=w.sum()
                wealth*=1+reward
            rewards.append(g)
        assert np.isfinite(a).all()
        print(market,seed,v,np.mean(rewards),a.min(),np.max(abs(a.sum(-1)-1)),(a@A.T-b).max(),flush=True)
        if market=='calibration':
            ref=list(csv.DictReader(open(pkg/f'stress_results/eval_optlayer_s{seed}.csv')))
            ref=[float(r['episode_reward']) for r in sorted(ref,key=lambda r:int(r['path_id'])) if r['explore']=='False' and float(r['vol_scale'])==1.]
            print('check vs Windows',seed,np.mean(ref),np.mean(abs(np.array(ref)-rewards)),flush=True)
        np.savez_compressed(here/f'opt_{market}_{seed}_{v}.npz',actions=a,A=A,b=b,rewards=rewards)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as pool:list(pool.map(replay,[(s,m) for m in ['calibration','test']for s in [1,2]]))

