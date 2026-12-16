"""Offline comparison of archived 150016-step policies on the same 200 paths.
Run with the PASPO project .venv. qpth 0.0.18 is in .cache/review-eval-deps.
"""
from pathlib import Path
import argparse, copy, csv, hashlib, io, json, pickle, sys
ROOT = Path.home() / 'Projects/paspo'
HERE = Path(__file__).resolve().parent
LOGS = HERE.parent / 'Teammate_Code_2026-12-12/NTU-MH6832-GroupWork/paspo_windows/.logging'
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'.cache/review-eval-deps'), str(ROOT/'financial-markets-gym')]
import numpy as np
import torch
from ray.rllib.utils.filter import MeanStdFilter
from ray.rllib.models.torch.fcnet import FullyConnectedNetwork
from models.autoregressive_model import TorchAutoregressiveActionModel
from models.lambda_custom_model import LambdaCustomModel
from action_distributions.generic_autoregressive_distribution import TorchAutoregressiveGenericDistribution
from action_distributions.distribution_dirichlet_custom import TorchDirichletCustomStable
from utils.opt_layer import OptLayer
from utils.polytope_loader import load_polytope
from financial_markets_gym.envs.financial_markets_env import FinancialMarketsEnv

class Metadata:
    def __init__(self,*args,**kwargs): pass
    def __setstate__(self,state): self.state=state

class Reader(pickle.Unpickler):
    # Never instantiate external policy classes or restore executable callbacks.
    def find_class(self,mod,name):
        if (mod,name)==('numpy','dtype'): return np.dtype
        if (mod,name)==('numpy.core.numeric','_frombuffer'): return np.core.numeric._frombuffer
        if mod.startswith(('policies.', 'utils.', 'ray.rllib.', 'gym.')): return Metadata
        raise pickle.UnpicklingError((mod,name))

def restore(path, env, A, b):
    method=path.parents[2].name.split('_')[0]
    worker=Reader(io.BytesIO(Reader(io.BytesIO(path.read_bytes())).load()['worker'])).load()
    saved=worker['state']['default_policy']
    stats=worker['filters']['default_policy'].state
    norm=MeanStdFilter((27,),demean=stats['demean'],destd=stats['destd'],clip=stats['clip'])
    norm.rs.__dict__.update(stats['rs'].state)
    assert norm.rs.n > 0 and norm.rs.mean.shape==(27,)
    with (path.parents[1]/'result.json').open() as fh:
        config=json.loads(next(fh))['config']
    assert config['evaluation_config']['explore'] and config['observation_filter']=='MeanStdFilter'
    assert config['env_config']['data_set_name']==env.model_choice
    mc=copy.deepcopy(config['model'])
    custom=mc['custom_model_config']
    assert custom['polytope_generation_data']=={'seed':2,'number_of_constraints':5}
    assert custom['polytope_generation_method']=='rejection_sampling_fin_env'
    spaces=(env.observation_space,env.action_space)
    layer=None
    if method=='paspo':
        # Initialization is overwritten in full by the checkpoint. No training.
        custom.update(uniform_bias_init=False,num_process_lp_solver=0,use_lp_parallel=False)
        net=TorchAutoregressiveActionModel(*spaces,32,mc,method)
        assert np.array_equal(A,net.A) and np.array_equal(b,net.b)
    elif method=='lagrange':
        net=LambdaCustomModel(*spaces,13,mc,method,number_of_constraints=len(b))
    else:
        assert method=='optlayer' and custom['optlayer_mode']=='CPC'
        net=FullyConnectedNetwork(*spaces,13,mc,method)
        layer=OptLayer(13,A,b,'cpu',normalize=custom['normalize_constraints'])
    net.load_state_dict({k:torch.as_tensor(v.copy()) for k,v in saved['weights'].items()},strict=True)
    net.eval()
    assert all(torch.isfinite(p).all() for p in net.parameters())
    def act(obs):
        x=torch.as_tensor(norm(obs,update=False),dtype=torch.float32)
        logits,_=net.forward({'obs_flat':x},[],None)
        if method=='paspo':
            action=TorchAutoregressiveGenericDistribution(logits,net).sample()
        else:
            action=TorchDirichletCustomStable(logits,net).sample()
            if layer is not None: action=layer(action)
        return action.numpy()
    return method,config['seed'],act

def write_csv(path, rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--pilot',action='store_true')
    args=ap.parse_args()
    n=4 if args.pilot else 200
    out=HERE/('pilot' if args.pilot else 'results')
    out.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    env=FinancialMarketsEnv(seed=2,env_mode='EVALUATION',env_mode_trajectory='PRESAMPLED',
        total_number_predetermined_eval_trajectory=200,include_cash_asset=True,
        include_unobservable_market_state_information_for_evaluation=False,
        data_set_name='model_parameter_data_set_G_markov_states_2_12')
    A,b=load_polytope(13,'seed','rejection_sampling_fin_env',{'seed':2,'number_of_constraints':5})
    with np.load(ROOT/'local_results/20261127-235946-finance-baseline-seed999/constraints.npz') as local:
        np.testing.assert_array_equal(A,local['A'])
        np.testing.assert_array_equal(b,local['b'])
    # Snapshot one common reset observation for each enumerated path.
    starts=[]
    first=[]
    for i in range(n):
        first.append(env.reset())
        env.current_predetermined_eval_trajectory_id=i
        snap=copy.copy(env)
        data=env.np_predetermined_eval_trajectories
        snap.np_predetermined_eval_trajectories=data[data[:,0]==i].copy()
        assert set(range(13)).issubset(snap.np_predetermined_eval_trajectories[:,1])
        starts.append(snap)
    first=np.array(first)
    ckpts=sorted(LOGS.glob('*_s[0-9]_*/*/checkpoint_000293/checkpoint-293'))
    assert len(ckpts)==8
    models=[restore(p,env,A,b) for p in ckpts]
    print('Loaded eight models with strict tensor matching and frozen observation filters.',flush=True)
    results=[]
    paths=[]
    for method,seed,act in models:
        market=[copy.copy(e) for e in starts]
        obs=first.copy()
        torch.manual_seed(12600+seed)
        actions=[]; rewards=[]; changes=[]; risky=[]; violation=[]
        for t in range(13):
            x=act(obs)
            assert x.shape==(n,13) and np.isfinite(x).all()
            assert np.abs(x.sum(1)-1).max()<1e-3 and x.min()>-1e-3
            delta=np.abs(x-obs[:,1:14])
            changes.append(delta.sum(1)/2)
            risky.append(delta[:,1:].sum(1))
            violation.append(((x@A.T-b)>1e-3).any(1))
            actions.append(x)
            vals=[e.step(a) for e,a in zip(market,x)]
            assert all(bool(v[2])==(t==12) for v in vals)
            obs=np.stack([v[0] for v in vals])
            r=np.array([v[1] for v in vals])
            np.testing.assert_allclose(r,(obs[:,14:]*x).sum(1),atol=1e-7)
            rewards.append(r)
        total=np.sum(rewards,axis=0)
        trades=np.mean(changes[1:],axis=0)
        volume=np.sum(risky,axis=0)
        violations=np.sum(violation,axis=0)
        results.append(dict(method=method,seed=seed,paths=n,reward=total.mean(),
            violations_per_episode=violations.mean(),violating_actions=int(violations.sum()),
            turnover_excluding_initial=trades.mean(),risky_volume_including_initial=volume.mean()))
        print(results[-1],flush=True)
        for i in range(n):
            paths.append(dict(method=method,seed=seed,path=i,reward=total[i],violating_actions=int(violations[i]),
                              turnover_excluding_initial=trades[i],risky_volume_including_initial=volume[i]))
        np.savez_compressed(out/f'{method}_s{seed}.npz',actions=actions,rewards=rewards,initial_obs=first,
                            violation=violation,A=A,b=b,turnover=changes,noncash_volume=risky)
    write_csv(out/'per_seed.csv',results)
    write_csv(out/'per_path.csv',paths)
    (out/'protocol.json').write_text(json.dumps(dict(paths=list(range(n)),steps_per_episode=13,
        torch_seed='12600 + training seed',environment_reset_seed=2,explore=True,fee=0,
        checkpoint_hashes={str(p.relative_to(LOGS)):hashlib.sha256(p.read_bytes()).hexdigest() for p in ckpts},
        torch_version=torch.__version__,numpy_version=np.__version__,qpth='0.0.18'),indent=2))
if __name__=='__main__': main()
