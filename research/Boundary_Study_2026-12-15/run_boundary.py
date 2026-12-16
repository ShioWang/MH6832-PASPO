"""Matched serial decisions. Each process covers one (seed, volatility) pair."""
import os,sys,time,hashlib,json,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'
here=Path(__file__).resolve().parent
pkg=here.parent/'Teammate_Code_2026-12-15/Groupwork_Code'
sys.path.insert(0,str(here.parent/'Matched_Evaluation_2026-12-13'))
fresh='--fresh' in sys.argv
out=here/('raw_fresh' if fresh else 'raw')
def run(job):
    seed,k=job
    import evaluate as e
    import numpy as np, torch, scipy
    from utils import lp_solver
    from boundary_rule import choose_rule
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    env=e.FinancialMarketsEnv(seed=2,env_mode='TRAINING',env_mode_trajectory='NORMAL',include_cash_asset=True,include_unobservable_market_state_information_for_evaluation=False,data_set_name='model_parameter_data_set_G_markov_states_2_12')
    A,b=e.load_polytope(13,'seed','rejection_sampling_fin_env',{'seed':2,'number_of_constraints':5})
    path=next((pkg/'training_logs').glob(f'paspo_s{seed}_*/*/checkpoint_000293/checkpoint-293'))
    _,sid,act=e.restore(path,env,A,b)
    assert sid==seed
    orig=e.TorchAutoregressiveGenericDistribution
    rules=[choose_rule(orig,eps) for eps in (0,1e-4)]
    errors=[]
    base_lp=lp_solver.linprog
    def log_lp(c,*args,**kwargs):
        res=base_lp(c,*args,**kwargs)
        if not res.success: errors.append([13-len(c),int(c[0]),int(res.status)])
        return res
    lp_solver.linprog=log_lp
    lp_solver.use_cache=False
    file=here/'paths_20261215.npz' if fresh else pkg/'stress_data/paths.npz'
    data=np.load(file,allow_pickle=False)[f'returns_k{k:g}']
    assert data.shape==(200,14,12)
    key=f's{seed}_v{k:g}'
    actions=np.empty((2,200,13,13))
    failed=np.zeros((2,200,13),int)
    logs=[]
    secs=np.zeros((2,200))
    start=time.perf_counter()
    for i,R in enumerate(data):
        for j in (i%2,1-i%2):
            e.TorchAutoregressiveGenericDistribution=rules[j]
            w=np.eye(13)[0];wealth=100.
            t0=time.perf_counter()
            for t in range(13):
                errors.clear()
                obs=np.r_[wealth,w,0.,R[t]][None,:]
                a=act(obs)[0].astype(float)
                assert np.isfinite(a).all()
                actions[j,i,t]=a
                failed[j,i,t]=len(errors)
                r=np.r_[0.,R[t+1]]
                g=a@r-np.maximum(-a,0).sum()*.03/12
                wealth*=1+g;w=a*(1+r);w/=w.sum()
                v=a@A.T-b
                if errors or max(v)>1e-3:
                    logs.append(dict(rule=j,path_id=i,step=t+1,errors=list(errors),residual=v.tolist()))
            secs[j,i]=time.perf_counter()-t0
        if (i+1)%25==0:print(key,i+1,round(time.perf_counter()-start,2),flush=True)
    meta=dict(seed=seed,vol=k,checkpoint=hashlib.sha256(path.read_bytes()).hexdigest(),market=hashlib.sha256(file.read_bytes()).hexdigest(),torch=torch.__version__,scipy=scipy.__version__,numpy=np.__version__,epsilon=[0,1e-4],failures=logs)
    (out/f'{key}.json').write_text(json.dumps(meta,indent=2))
    np.savez_compressed(out/f'{key}.npz',actions=actions,failed=failed,secs=secs,A=A,b=b)
    return key
if __name__=='__main__':
    out.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        print(list(pool.map(run,[(s,v) for s in [1,2] for v in [1.,1.5]])))
