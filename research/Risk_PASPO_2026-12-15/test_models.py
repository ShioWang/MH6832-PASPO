from common import *
from concurrent.futures import ProcessPoolExecutor
def test(job):
    s,arm,vol,rule=job
    import torch
    from restore import TorchAutoregressiveGenericDistribution as Dist
    from boundary_rule import choose_rule
    from utils import lp_solver
    net,norm=load(s)
    n=norm.rs.n
    expected=read(logs/f's{s}_{arm if arm!="base" else "plain"}.csv')
    assert len(expected)==40 and digest(net)==expected[0]['start_hash']
    if arm!='base':
        with np.load(wt/f's{s}_{arm}_40.npz') as d:
            net.load_state_dict({k:torch.as_tensor(d[k].copy())for k in d.files},strict=True)
        assert digest(net)==expected[-1]['end_hash']
    net.eval()
    Guard=choose_rule(Dist,1e-4)
    market=np.load(raw/'test.npz')[vol]
    name=f's{s}_{arm}_{vol}_{rule}'
    start=time.monotonic()
    actions=np.empty((400,13,13));gains=np.empty((400,13))
    lp=lp_solver.linprog;fail=[]
    def trace(c,*args,**kwargs):
        res=lp(c,*args,**kwargs)
        if not res.success:fail.append((i,t,13-len(c),int(c[0]),int(res.status)))
        return res
    lp_solver.linprog=trace
    lp_solver.cache_dict=lp_solver.LRUCache(32000)
    try:
        with torch.no_grad():
            for i,R in enumerate(market):
                torch.manual_seed(7000000+i+10000*s)
                w=np.eye(13)[0];nav=100.
                for t in range(13):
                    x=torch.as_tensor(norm(np.r_[nav,w,0.,R[t]][None,:],update=False),dtype=torch.float32)
                    z=net.forward({'obs_flat':x},[],None)[0]
                    a=(Guard(z,net).deterministic_sample() if rule=='mode' else Dist(z,net).sample()).numpy()[0].astype(float)
                    ret=np.r_[0.,R[t+1]]
                    g=a@ret-np.maximum(-a,0).sum()*.03/12
                    w=a*(1+ret);w/=w.sum();nav*=1+g
                    gains[i,t]=g;actions[i,t]=a
    finally:lp_solver.linprog=lp
    assert np.isfinite(actions).all() and np.isfinite(gains).all() and n==norm.rs.n
    np.savez_compressed(raw/(name+'.npz'),actions=actions,gain=gains,A=net.A,b=net.b,failed=np.array(fail,dtype=int).reshape(-1,5),net_hash=digest(net))
    print(now(),name,round(time.monotonic()-start,2),'LP failures',len(fail),flush=True)
    return name
if __name__=='__main__':
    assert 'TRAIN_DONE' in (logs/'train.log').read_text()
    jobs=[(s,arm,vol,rule)for rule in ['mode','sample'] for arm in ['base','plain','risk'] for s in (1,2)for vol in ['normal','stress']]
    with ProcessPoolExecutor(max_workers=4) as pool:
        assert len(list(pool.map(test,jobs)))==24
    print(now(),'TEST_DONE')
