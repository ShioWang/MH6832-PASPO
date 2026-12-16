"""PASPO portfolio mixing, one process per model and volatility, serial inference per path."""
import os,sys,time,csv,json,hashlib,platform
from datetime import datetime,timezone
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[name]='1'
import numpy as np
here=Path(__file__).resolve().parent
raw=here/'raw'
base=here.parent
pkg=Path(os.environ.get('GROUPWORK_ROOT',base.parent/'Teammate_Code_2026-12-15/Groupwork_Code'))
def stamp():return datetime.now(timezone.utc).isoformat()
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def checkpoint(s):return next((pkg/'training_logs').glob(f'paspo_s{s}_*/*/checkpoint_000293/checkpoint-293'))
def prep():
    raw.mkdir(exist_ok=True)
    assert sha(here/'protocol.md') in (here/'protocol.lock').read_text()
    hmm=next(pkg.glob('financial-markets-gym/**/model_parameter_data_set_G_markov_states_2_12.json'))
    H=json.loads(hmm.read_text())
    mu,cov,P,p0=[np.array(H['model.'+k+'_']) for k in ('means','covars','transmat','startprob')]
    rng=np.random.default_rng(68321503);N=400
    S=np.zeros((N,14),int);S[:,0]=rng.choice(2,N,p=p0)
    for t in range(1,14):S[:,t]=(rng.random(N)>P[S[:,t-1],0])
    z=rng.standard_normal((N,14,12))
    shock=np.einsum('ntij,ntj->nti',np.linalg.cholesky(cov)[S],z)
    old=pkg/'stress_data/paths.npz'
    datasets=[old,base/'paths_20261215.npz']
    assert len({x.tobytes() for x in np.concatenate([z]+[np.load(q)['z'] for q in datasets])})==800
    np.savez_compressed(raw/'market.npz',states=S,z=z,**{f'k{k}':mu[S]+k*shock for k in [1,1.5]})
    prior=base/'dynamic_study/control_weights.csv'
    with prior.open() as f: rows=list(csv.DictReader(f))
    inputs=[hmm,*datasets,prior,here/'run.py',here/'restore.py',here/'boundary_rule.py',here/'protocol.md',raw/'market.npz']
    anchors=[]
    for s in [1,2]:
        q=base/f'raw/s{s}_v1.npz';ck=checkpoint(s)
        inputs.extend([q,ck,ck.parents[1]/'result.json'])
        a=np.load(q)['actions'][1];w=a.mean((0,1));w/=w.sum()
        ref=next(r for r in rows if r['method']=='PASPO' and r['rule']=='fixed' and int(r['seed'])==s)
        np.testing.assert_allclose(w,[float(ref[f'w{i}'])for i in range(13)],atol=1e-12,rtol=0)
        anchors.append(w)
    np.save(raw/'anchors.npy',np.stack(anchors))
    record=dict(start=stamp(),market_seed=68321503,model_seeds=[1,2],n=400,vol=[1,1.5],fee_bps=[0,10],alpha=[0,.25,.5,.75,1],python=sys.version,platform=platform.platform(),numpy=np.__version__,inputs={str(f.relative_to(base.parent) if f.is_relative_to(base.parent) else f.name):sha(f) for f in inputs})
    (here/'manifest.json').write_text(json.dumps(record,indent=2))
def play(R,w0,alpha,c,act):
    w=np.eye(13)[0];wealth=100.
    trades=np.empty((13,13));targets=np.zeros((13,13));gain=np.zeros(13);fees=np.zeros(13)
    for t in range(13):
        if alpha:
            targets[t]=act(np.r_[wealth,w,0.,R[t]][None,:])[0]
        a=alpha*targets[t]+(1-alpha)*w0
        trades[t]=a
        fees[t]=c*np.abs(a[1:]-w[1:]).sum()
        ret=np.r_[0.,R[t+1]]
        gain[t]=a@ret-fees[t]-np.maximum(-a,0).sum()*.03/12
        wealth*=1+gain[t];w=a*(1+ret);w/=w.sum()
    assert np.isfinite(trades).all() and np.isfinite(wealth)
    return trades,targets,gain,fees
def run(job):
    s,v=job
    import restore as e
    import torch,scipy
    from utils import lp_solver
    from boundary_rule import choose_rule
    torch.set_num_threads(1);torch.set_grad_enabled(False)
    lp_solver.use_cache=False
    e.TorchAutoregressiveGenericDistribution=choose_rule(e.TorchAutoregressiveGenericDistribution,1e-4)
    env=e.FinancialMarketsEnv(seed=2,env_mode='TRAINING',env_mode_trajectory='NORMAL',include_cash_asset=True,include_unobservable_market_state_information_for_evaluation=False,data_set_name='model_parameter_data_set_G_markov_states_2_12')
    A,b=e.load_polytope(13,'seed','rejection_sampling_fin_env',{'seed':2,'number_of_constraints':5})
    _,sid,act=e.restore(checkpoint(s),env,A,b)
    assert s==sid
    w=np.load(raw/'anchors.npy')[s-1];assert abs(w.sum()-1)<1e-12 and w.min()>=0 and (A@w-b).max()<=1e-6
    prev=np.load(base/f'raw_fresh/s{s}_v{v}.npz')['actions'][1]
    before=np.load(base/'paths_20261215.npz')[f'returns_k{v}']
    err=max(abs(play(before[i],w,1,0,act)[0]-prev[i]).max() for i in [0,1,8,40,119,199])
    print(stamp(),s,v,'control error',err,'torch',torch.__version__,'scipy',scipy.__version__,flush=True)
    assert err<1e-7
    market=np.load(raw/'market.npz')[f'k{v}']
    failed=[];lp=lp_solver.linprog
    def traced(c,*args,**kwargs):
        res=lp(c,*args,**kwargs)
        if not res.success:failed.append((pid,13-len(c),int(c[0]),int(res.status)))
        return res
    lp_solver.linprog=traced
    for bp in (0,10):
        for a in (0,.25,.5,.75,1):
            name=f's{s}_v{v}_bp{bp}_a{int(100*a)}'
            t0=time.perf_counter();failed.clear()
            records=[]
            for pid,path in enumerate(market):
                records.append(play(path,w,a,bp/10000,act))
            x,y,g,f=map(np.array,zip(*records))
            np.savez_compressed(raw/(name+'.npz'),executed=x,proposal=y,gain=g,fees=f,A=A,b=b,failed=np.array(failed,dtype=int).reshape(-1,4))
            print(stamp(),name,len(records),'LP errors',len(failed),'seconds',round(time.perf_counter()-t0,2),flush=True)
    return job
if __name__=='__main__':
    prep()
    with ProcessPoolExecutor(max_workers=4)as pool:
        print(list(pool.map(run,[(s,v) for s in (1,2) for v in (1,1.5)])))
    print(stamp(),'completed')

