"""Return-vector ablations. No fitting or changes to market settlement."""
from pathlib import Path
import os,sys,time,json,hashlib
from concurrent.futures import ProcessPoolExecutor
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
here=Path(__file__).resolve().parent
base=here.parent
pkg=base.parent/'Teammate_Code_2026-12-15/Groupwork_Code'
sys.path[:0]=[str(base),str(base.parent/'Matched_Evaluation_2026-12-13')]
labels=['true','zero','mean','shuffle1','shuffle2','shuffle3']
def perms():
    import numpy as np
    rng=np.random.default_rng(68322026)
    out=[]
    while len(out)<3:
        p=rng.permutation(200)
        if np.all(p!=np.arange(200)) and all(np.all(p!=z) for z in out): out.append(p)
    return np.array(out)
def run(args):
    method,seed=args
    import evaluate as e
    from utils import lp_solver
    from boundary_rule import choose_rule
    import torch,numpy as np
    torch.set_num_threads(1);torch.set_grad_enabled(False)
    env=e.FinancialMarketsEnv(seed=2,env_mode='TRAINING',env_mode_trajectory='NORMAL',include_cash_asset=True,include_unobservable_market_state_information_for_evaluation=False,data_set_name='model_parameter_data_set_G_markov_states_2_12')
    A,b=e.load_polytope(13,'seed','rejection_sampling_fin_env',{'seed':2,'number_of_constraints':5})
    model=next((pkg/'training_logs').glob(f'{method}_s{seed}_*/*/checkpoint_000293/checkpoint-293'))
    if method=='paspo':
        e.TorchAutoregressiveGenericDistribution=choose_rule(e.TorchAutoregressiveGenericDistribution,1e-4)
        lp_solver.use_cache=False
    else:
        class Deterministic(e.TorchDirichletCustomStable):
            def sample(self):return self.deterministic_sample()
        e.TorchDirichletCustomStable=Deterministic
    _,sid,act=e.restore(model,env,A,b)
    assert sid==seed
    market=base/'paths_20261215.npz'
    cal=pkg/'stress_data/paths.npz'
    means=np.load(cal)['returns_k1'][:,:13].mean((0,1))
    sh=perms()
    for vol in (1,1.5):
        key=f'{method}_s{seed}_v{vol}'
        R=np.load(market)[f'returns_k{vol}']
        assert R.shape==(200,14,12)
        signals=np.stack([R[:,:13],np.zeros_like(R[:,:13]),np.broadcast_to(means,(200,13,12)),*(R[p,:13] for p in sh)])
        acts=np.zeros((len(labels),200,13,13));metrics=np.zeros((len(labels),200,2))
        began=time.perf_counter()
        for j,label in enumerate(labels):
            for pid,path in enumerate(R):
                wealth=100.;w=np.eye(13)[0];g=0.
                for t in range(13):
                    obs=np.r_[wealth,w,0.,signals[j,pid,t]][None,:]
                    a=act(obs)[0].astype(float)
                    assert np.isfinite(a).all()
                    acts[j,pid,t]=a
                    r=np.r_[0.,path[t+1]]
                    gain=a@r-np.maximum(-a,0).sum()*.03/12
                    g+=gain;wealth*=1+gain
                    w=a*(1+r);w/=w.sum()
                metrics[j,pid]=[g,wealth/100-1]
            print(key,label,round(time.perf_counter()-began,1),metrics[j,:,1].mean(),flush=True)
            if j==0:
                prior=(np.load(base/f'raw_fresh/s{seed}_v{vol}.npz')['actions'][1] if method=='paspo' else np.load(base/f'dynamic_study/opt_test_{seed}_{vol}.npz')['actions'])
                print('control max abs diff',key,np.abs(acts[0]-prior).max(),flush=True)
        np.savez_compressed(here/'raw'/f'{key}.npz',actions=acts,metrics=metrics,A=A,b=b,means=means,donors=sh,labels=labels,checkpoint=hashlib.sha256(model.read_bytes()).hexdigest(),path_hash=hashlib.sha256(market.read_bytes()).hexdigest())
    return method,seed
if __name__=='__main__':
    (here/'raw').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        print(list(pool.map(run,[(m,s) for m in ('paspo','optlayer') for s in (1,2)])))
