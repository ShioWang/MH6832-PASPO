"""Numerical spot check in optimizer-sized batches against original distribution."""
from train import *
def check(s,arm,step):
    net,filt=load(s)
    if step==40:
        with np.load(wt/f's{s}_{arm}_40.npz') as d:
            net.load_state_dict({k:torch.as_tensor(d[k].copy())for k in d.files},strict=True)
    paths=np.load(raw/f'train{s}.npz')['normal'][40*(step-1):40*step]
    act=np.load(raw/f'train_actions_s{s}_{arm}.npz')['actions'][step-1]
    nav=np.full(40,100.);w=np.zeros((40,13));w[:,0]=1
    states=[]
    for t in range(13):
        states.append(filt(obs(nav,w,paths[:,t]),update=False))
        g,w=advance(act[:,t],paths[:,t+1]);nav*=1+g
    idx=np.random.default_rng(82000+step+s*1000).permutation(520)[:65]
    x=torch.as_tensor(np.concatenate(states)[idx],dtype=torch.float32)
    a=torch.as_tensor(act.transpose(1,0,2).reshape(-1,13)[idx],dtype=torch.float32)
    z=net.forward({'obs_flat':x},[],None)[0]
    dist=Record(z,net);dist.bounds=[]
    lp=dist.logp(a);h=dist.entropy()
    bd=torch.tensor(np.stack(dist.bounds,axis=1),dtype=torch.float32)
    params=list(net.parameters())
    def gradients(lp,h):
        g=torch.autograd.grad((lp+.01*h).mean(),params,allow_unused=True)
        return torch.cat([u.flatten()for u in g if u is not None])
    g1=gradients(lp,h)
    lp2,h2,_=replay(net,x,a,bd)
    g2=gradients(lp2,h2)
    info=dict(seed=s,arm=arm,step=step,lp=(lp-lp2).abs().max().item(),entropy=(h-h2).abs().max().item(),abs_grad=(g1-g2).abs().max().item(),rel_norm=((g1-g2).norm()/g1.norm().clamp(min=1e-12)).item())
    print(info,flush=True)
    return info
out=[check(s,arm,k)for s in [1,2]for arm in ['plain','risk']for k in [1,40]]
save(results/'optimizer_check.csv',out)
assert all(max(d['lp'],d['entropy'],d['rel_norm'])<.001 for d in out)
print('PASS')
