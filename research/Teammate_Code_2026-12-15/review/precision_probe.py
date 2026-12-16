from pathlib import Path
import sys, csv, json
here=Path(__file__).resolve().parent
pkg=here.parent/'Groupwork_Code'
sys.path.insert(0,str(here.parents[1]/'Matched_Evaluation_2026-12-13'))
import evaluate as e
import numpy as np, torch
from utils import lp_solver
torch.set_num_threads(1)
torch.set_grad_enabled(False)
env=e.FinancialMarketsEnv(seed=2,env_mode='TRAINING',env_mode_trajectory='NORMAL',include_cash_asset=True,include_unobservable_market_state_information_for_evaluation=False,data_set_name='model_parameter_data_set_G_markov_states_2_12')
A,b=e.load_polytope(13,'seed','rejection_sampling_fin_env',{'seed':2,'number_of_constraints':5})
path=next((pkg/'training_logs').glob('paspo_s1*/*/checkpoint_000293/checkpoint-293'))
_,_,act=e.restore(path,env,A,b)
dist=e.TorchAutoregressiveGenericDistribution
dist.sample=dist.deterministic_sample
import inspect,textwrap
# Isolate one difference: remaining budget arithmetic. No source files changed.
src=textwrap.dedent(inspect.getsource(dist._forward))
assert src.count("dtype=np.float32")==1
ns=dist._forward.__globals__.copy()
exec(src.replace("dtype=np.float32","dtype=np.float64"),ns)
dist._forward=ns['_forward']
base_lp=lp_solver.linprog
errors=[]
def log_lp(c,*args,**kwargs):
    res=base_lp(c,*args,**kwargs)
    if not res.success: errors.append((13-len(c),int(c[0]),res.status))
    return res
lp_solver.linprog=log_lp
lp_solver.use_cache=False
data=np.load(pkg/'stress_data/paths.npz',allow_pickle=False)
rows=list(csv.DictReader(open(pkg/'stress_results/eval_paspo_s1.csv')))
res=[]
for row in rows:
    if int(row['steps_violating'])==0: continue
    k=float(row['vol_scale']); i=int(row['path_id']); R=data[f'returns_k{k:g}'][i]
    w=np.eye(13)[0]; wealth=100.; rew=0.; bad=[]; fails=[]; mx=0.
    for t in range(13):
        errors.clear()
        obs=np.r_[wealth,w,0.,R[t]][None,:]
        a=act(obs)[0].astype(float)
        v=a@A.T-b
        mx=max(mx,v.max())
        if errors: fails.append((t+1,list(errors)))
        if v.max()>1e-3: bad.append([t+1,int(v.argmax()+1),float(v.max()),a.tolist(),list(errors)])
        r=np.r_[0.,R[t+1]]
        g=a@r-np.maximum(-a,0).sum()*.03/12
        rew+=g;wealth*=1+g;w=a*(1+r); w/=w.sum()
    item=dict(scale=k,path=i,archive_max=float(row['max_violation']),local_max=mx,reward_diff=rew-float(row['episode_reward']),violations=bad,lp_failures=fails)
    res.append(item)
    print(k,i,'archive',round(item['archive_max'],6),'local',round(mx,6),'delta_R',round(item['reward_diff'],7),'failed LP steps',[f[0] for f in fails],'viol',[(a[0],a[1],a[-1][:2]) for a in bad],flush=True)
(here/'precision_probe.json').write_text(json.dumps(res,indent=2))

