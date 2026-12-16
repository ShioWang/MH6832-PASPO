import sys,os,csv,json,hashlib,platform,time
from pathlib import Path
from datetime import datetime,timezone
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import numpy as np
here=Path(__file__).resolve().parent
pkg=Path(os.environ.get('GROUPWORK_ROOT',here.parent/'Teammate_Code_2026-12-15/Groupwork_Code'))
raw=here/'raw';wt=here/'weights';results=here/'results';logs=here/'logs'
def now():return datetime.now(timezone.utc).isoformat()
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def save(f,rows):
    with f.open('w',newline='') as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def read(f):
    with f.open() as file:return list(csv.DictReader(file))
def ckpt(s):return next((pkg/'training_logs').glob(f'paspo_s{s}_*/*/checkpoint_000293/checkpoint-293'))
def load(s):
    import torch,restore as e
    torch.set_num_threads(1)
    torch.manual_seed(9800+s)
    env=e.FinancialMarketsEnv(seed=2,env_mode='TRAINING',env_mode_trajectory='NORMAL',include_cash_asset=True,include_unobservable_market_state_information_for_evaluation=False,data_set_name='model_parameter_data_set_G_markov_states_2_12')
    A,b=e.load_polytope(13,'seed','rejection_sampling_fin_env',{'seed':2,'number_of_constraints':5})
    model,norm,config=e.restore(ckpt(s),env,A,b)
    assert config['seed']==s and config['gamma']==1
    return model,norm
def digest(net):
    return hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes()for _,v in sorted(net.state_dict().items()))).hexdigest()
def market_file():return next(pkg.glob('financial-markets-gym/**/model_parameter_data_set_G_markov_states_2_12.json'))
def generate(seed,n):
    cfg=json.loads(market_file().read_text())
    mu,cov,P,p0=[np.array(cfg['model.'+k+'_']) for k in ('means','covars','transmat','startprob')]
    r=np.random.default_rng(seed)
    st=np.zeros((n,14),int);st[:,0]=r.choice(2,n,p=p0)
    for j in range(1,14):st[:,j]=r.random(n)>P[st[:,j-1],0]
    z=r.standard_normal((n,14,12));eps=np.einsum('ntij,ntj->nti',np.linalg.cholesky(cov)[st],z)
    return dict(states=st,z=z,normal=mu[st]+eps,stress=mu[st]+1.5*eps)
def prepare():
    assert sha(here/'protocol.md') in (here/'protocol.lock').read_text()
    for d in (raw,wt,results,logs):d.mkdir(exist_ok=True)
    all_z=[];files=[market_file(),here/'protocol.md',here/'common.py',here/'restore.py',here/'train.py',here/'boundary_rule.py']
    for s in (1,2,0):
        seed,n=(68324000+s,1600) if s else (68324991,400)
        dat=generate(seed,n)
        all_z.extend([q.tobytes() for q in dat['z']])
        if s:dat.pop('stress');files.extend([ckpt(s),ckpt(s).parents[1]/'result.json'])
        path=raw/(f'train{s}.npz' if s else 'test.npz')
        np.savez_compressed(path,**dat);files.append(path)
    assert len(set(all_z))==3600
    import scipy,torch
    meta=dict(start=now(),platform=platform.platform(),py=sys.version,torch=torch.__version__,scipy=scipy.__version__,numpy=np.__version__,sha256={str(f.relative_to(here.parent) if f.is_relative_to(here.parent) else f.name):sha(f) for f in files})
    (here/'manifest.json').write_text(json.dumps(meta,indent=2))
def advance(a,r):
    g=(a[:,1:]*r).sum(1)-np.maximum(-a,0).sum(1)*.03/12
    w=a.copy();w[:,1:]*=(1+r);w/=w.sum(1,keepdims=True)
    return g,w
def obs(nav,w,r):
    return np.column_stack([nav,w,np.zeros(len(w)),r])
def safety(a,A,b):
    v=np.maximum(a@A.T-b,0).max(-1)
    bad=(v>1e-3)|(a.min(-1)<-1e-3)|(a.max(-1)>1.001)|(abs(a.sum(-1)-1)>1e-3)
    return bad,v

