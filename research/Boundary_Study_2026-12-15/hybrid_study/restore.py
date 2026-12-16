from pathlib import Path
import argparse, copy, csv, hashlib, io, json, pickle, sys
import os
ROOT = Path(os.environ.get('PASPO_ROOT', Path.home()/'Projects/paspo'))
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'.cache/review-eval-deps'), str(ROOT/'financial-markets-gym')]
import numpy as np
import torch
from ray.rllib.utils.filter import MeanStdFilter
from models.autoregressive_model import TorchAutoregressiveActionModel
from action_distributions.generic_autoregressive_distribution import TorchAutoregressiveGenericDistribution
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
    assert method=='paspo'
    custom.update(uniform_bias_init=False,num_process_lp_solver=0,use_lp_parallel=False)
    net=TorchAutoregressiveActionModel(*spaces,32,mc,method)
    assert np.array_equal(A,net.A) and np.array_equal(b,net.b)
    net.load_state_dict({k:torch.as_tensor(v.copy()) for k,v in saved['weights'].items()},strict=True)
    net.eval()
    assert all(torch.isfinite(p).all() for p in net.parameters())
    def act(obs):
        x=torch.as_tensor(norm(obs,update=False),dtype=torch.float32)
        logits,_=net.forward({'obs_flat':x},[],None)
        action=TorchAutoregressiveGenericDistribution(logits,net).deterministic_sample()
        return action.numpy()
    return method,config['seed'],act
