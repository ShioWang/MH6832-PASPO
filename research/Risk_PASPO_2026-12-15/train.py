"""Matched on-policy PPO fine-tuning. Use only complete 13-step episodes."""
from common import *
from concurrent.futures import ProcessPoolExecutor
import torch
from restore import TorchAutoregressiveGenericDistribution as Dist
from action_distributions.stable_beta import StableBeta

class Record(Dist):
    def evaluate_polytope_boundaries(self,A,b,u):
        lo,hi=super().evaluate_polytope_boundaries(A,b,u)
        self.bounds.append(np.stack([lo,hi],-1))
        return lo,hi

def replay(net,x,a,bounds):
    # add_only_action=True. Bounds for a given prefix are independent of network weights.
    z=net.forward({'obs_flat':x},[],None)[0]
    params=torch.stack([h(torch.cat([z,a[:,:j]],1) if j else z) for j,h in enumerate(net.heads)],dim=1).exp()
    lo,hi=bounds.unbind(2)
    active=((hi-lo)>=1e-4)&(hi>1e-4)
    width=torch.where(active,hi-lo,torch.ones_like(hi))
    dist=StableBeta(params[:,:,0],params[:,:,1],validate_args=False)
    v=(a[:,:12]-lo)/width
    lp=(dist.log_prob(v)-width.log()).masked_fill(~active,0).sum(1)
    ent=(dist.entropy()+width.log()).masked_fill(~active,0).sum(1)
    return lp,ent,net.value_function()

@torch.no_grad()
def collect(net,filt,paths,step,s):
    net.eval()
    n=len(paths);w=np.zeros((n,13));w[:,0]=1.;nav=np.full(n,100.)
    torch.manual_seed(200000*s+step)
    buf=[]
    for t in range(13):
        x=torch.as_tensor(filt(obs(nav,w,paths[:,t]),update=False),dtype=torch.float32)
        assert x.shape==(n,27)
        features=net.forward({'obs_flat':x},[],None)[0]
        dist=Record(features,net);dist.bounds=[]
        a=dist.sample()
        bd=torch.as_tensor(np.stack(dist.bounds,axis=1),dtype=torch.float32)
        g,w=advance(a.numpy().astype(float),paths[:,t+1])
        nav*=1+g
        buf.append((x,a,bd,dist.sampled_action_logp(),dist.entropy(),net.value_function(),torch.tensor(g,dtype=torch.float32)))
    return tuple(torch.stack(y,0)for y in zip(*buf))

def update(net,opt,batch,risk,s,step,epochs=4):
    x,a,bd,old,entropy,value,g=batch
    shaped=g-10*risk*g.clamp(max=0).square()
    with torch.no_grad():
        adv=torch.zeros_like(value)
        for t in reversed(range(13)):
            adv[t]=shaped[t]-value[t]+(value[t+1]+.95*adv[t+1] if t<12 else 0)
        targets=adv+value
        adv=(adv-adv.mean())/adv.std(unbiased=False).clamp(min=1e-8)
    x,a,bd,old,entropy,value,adv,targets=[t.flatten(0,1)for t in [x,a,bd,old,entropy,value,adv,targets]]
    with torch.no_grad():
        # Reproduce the rollout batch layout for the equality check. The 65-sample optimizer is unchanged.
        lp,h,v=[torch.cat(parts) for parts in zip(*[
            replay(net,x[i:i+40],a[i:i+40],bd[i:i+40]) for i in range(0,len(x),40)])]
        lp_error=(lp-old).abs().max().item();ent_error=(h-entropy).abs().max().item()
        assert lp_error<.001 and ent_error<.001 and (v-value).abs().max()<.001,(lp_error,ent_error)
    net.train()
    tot=[]
    rng=np.random.default_rng(82000+step+s*1000)
    for _ in range(epochs):
        for index in rng.permutation(len(old)).reshape(-1,65):
            lp,h,v=replay(net,x[index],a[index],bd[index])
            r=(lp-old[index]).exp()
            surrogate=torch.minimum(r*adv[index],r.clamp(.7,1.3)*adv[index])
            pol=-surrogate.mean();vf=(v-targets[index]).square().mean()
            loss=pol+.5*vf-.01*h.mean()
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True);loss.backward()
            gn=torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            tot.append([loss.item(),pol.item(),vf.item(),h.mean().item(),gn.item(),(abs(r-1)>.3).float().mean().item()])
    assert all(torch.isfinite(p).all()for p in net.parameters())
    return dict(zip(['loss','policy','value_mse','entropy','gradient_norm','clip_fraction'],np.mean(tot,0)),lp_error=lp_error,entropy_error=ent_error)
def run(args):
    s,risk,pilot=args
    name=('pilot_' if pilot else '')+f's{s}_'+('risk' if risk else 'plain')
    net,filt=load(s)
    initial=digest(net);before={k:v.detach().clone() for k,v in net.state_dict().items()}
    nobs=int(filt.rs.n)
    opt=torch.optim.Adam(net.parameters(),lr=.0003,betas=(.99,.99),weight_decay=.001)
    paths=(generate(609999,40)['normal'] if pilot else np.load(raw/f'train{s}.npz')['normal'])
    st=time.monotonic()
    print(now(),name,'init',initial,flush=True)
    rows=[];actions=[]
    for step in range(1,2 if pilot else 41):
        batch=collect(net,filt,paths[(step-1)*40:step*40],step,s)
        a=batch[1].numpy().astype(float).transpose(1,0,2)
        g=batch[-1].numpy().T
        bad,v=safety(a,net.A,net.b)
        info=update(net,opt,batch,risk,s,step)
        change=max((net.state_dict()[k]-u).abs().max().item() for k,u in before.items())
        assert change>0 and int(filt.rs.n)==nobs
        rec=dict(step=step,seed=s,risk=risk,samples=520*step,start_hash=initial,end_hash=digest(net),action_hash=hashlib.sha256(a.tobytes()).hexdigest(),reward=g.sum(1).mean(),shaped=(g-risk*10*np.minimum(g,0)**2).sum(1).mean(),cum=((1+g).prod(1)-1).mean(),loss_square=np.minimum(g,0).astype(float).__pow__(2).sum(1).mean(),violations=int(bad.sum()),max_excess=v.max(),weight_change=change,filter_count=nobs,**info,seconds=time.monotonic()-st)
        actions.append(a);rows.append(rec)
        save(logs/(name+'.csv'),rows)
        if step==1 or step%5==0:print(now(),name,step,round(rec['seconds'],1),'max logp diff',rec['lp_error'],'weight delta',change,flush=True)
        if not pilot and step%10==0:
            np.savez_compressed(wt/f'{name}_{step}.npz',**{k:v.detach().numpy()for k,v in net.state_dict().items()})
    if not pilot:np.savez_compressed(raw/f'train_actions_{name}.npz',actions=np.stack(actions),A=net.A,b=net.b)
    return name
if __name__=='__main__':
    if '--pilot' in sys.argv:
        for risk in (0,1):run((1,risk,True))
    else:
        prepare()
        with ProcessPoolExecutor(max_workers=4) as pool:print(list(pool.map(run,[(s,r,False)for s in (1,2) for r in (0,1)])))
        print(now(),'TRAIN_DONE')

