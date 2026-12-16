from common import *
def summary(d):
    return dict(tail=np.sort(d['cum'])[:20].mean(),**{k:x.mean()for k,x in d.items()})
def metrics(g,a,path):
    nav=np.column_stack([np.ones(len(g)),(1+g).cumprod(1)])
    cum=nav[:,-1]-1
    drift=a.copy();drift[:,:,1:]*=1+path[:,1:]
    drift/=drift.sum(-1,keepdims=True)
    return dict(cum=cum,mdd=(1-nav/np.maximum.accumulate(nav,1)).max(1),turn=abs(a[:,1:]-drift[:,:-1]).sum(-1).mean(1)/2,
                cash=a[:,:,0].mean(1),loss=(cum<0).astype(float),reward=g.sum(1),downside2=(np.minimum(g,0)**2).sum(1))
def b_tail(x,ix):
    b=np.empty(len(ix))
    for i in range(0,len(ix),500):
        b[i:i+500]=np.partition(x[:,ix[i:i+500]],19,axis=-1)[...,:20].mean(-1).mean(0)
    return b
def main():
    assert 'TEST_DONE' in (logs/'test.log').read_text()
    ix=np.random.default_rng(68325991).integers(0,400,(10000,400),dtype=np.int32)
    episodes=[];by_seed=[];average=[];changes=[];avgweights=[]
    market=np.load(raw/'test.npz')
    for vol in ['stress','normal']:
        for rule in ['mode','sample']:
            scores={};boot={};stats={}
            for arm in ['base','plain','risk']:
                info=dict(vol=vol,rule=rule,arm=arm)
                obs=[];means=[]
                for s in (1,2):
                    with np.load(raw/f's{s}_{arm}_{vol}_{rule}.npz')as d:
                        a,g=d['actions'],d['gain']
                        bad,v=safety(a,d['A'],d['b'])
                        out=metrics(g,a,market[vol])
                        m=summary(out);obs.append(out);means.append(m)
                        avgweights.append(dict(**info,seed=s,**{f'w{i}':q for i,q in enumerate(a.mean((0,1)))}))
                        by_seed.append(dict(**info,seed=s,**m,violations=int(bad.sum()),lp_failures=len(d['failed']),linear_excess=v.max()))
                        rank=np.argsort(np.argsort(out['cum']))+1
                        for i in range(400):
                            episodes.append(dict(**info,seed=s,path=i,**{k:x[i] for k,x in out.items()},rank=rank[i],violations=int(bad[i].sum())))
                stats[arm]={k:np.mean([m[k]for m in means])for k in means[0]}
                average.append(dict(**info,**stats[arm],violations=sum(x['violations']for x in by_seed[-2:]),lp_failures=sum(x['lp_failures']for x in by_seed[-2:])))
                scores[arm]={k:np.stack([o[k]for o in obs]) for k in obs[0]}
                boot[arm]=dict(tail=b_tail(scores[arm]['cum'],ix))
                for k,x in scores[arm].items():boot[arm][k]=x.mean(0)[ix].mean(-1)
            for arm,ref in [('risk','plain'),('risk','base'),('plain','base')]:
                for k,m in stats[arm].items():
                    low,high=np.quantile(boot[arm][k]-boot[ref][k],[.025,.975])
                    ds=[next(q[k]for q in by_seed[-6:]if q['arm']==arm and q['seed']==s)-next(q[k]for q in by_seed[-6:]if q['arm']==ref and q['seed']==s)for s in [1,2]]
                    assert abs(m-stats[ref][k]-np.mean(ds))<1e-12
                    changes.append(dict(vol=vol,rule=rule,comparison=arm+'-'+ref,metric=k,delta=m-stats[ref][k],lo=low,hi=high,s1=ds[0],s2=ds[1]))
    assert len(episodes)==9600 and len(changes)==96
    for name,rows in [('episodes',episodes),('by_seed',by_seed),('summary',average),('contrasts',changes),('avg_weights',avgweights)]:
        save(results/(name+'.csv'),rows)
    training=[]
    for s in (1,2):
        for arm in ['plain','risk']:
            h=read(logs/f's{s}_{arm}.csv')
            for start in [0,10,20,30]:
                chunk=h[start:start+10]
                training.append(dict(seed=s,arm=arm,start=start+1,end=start+10,**{k:np.mean([float(r[k])for r in chunk])for k in ['reward','shaped','cum','loss_square','loss','value_mse','clip_fraction']},seconds=chunk[-1]['seconds']))
    save(results/'training.csv',training)
    print(now(),'PASS 9600 episodes, 10000 paired bootstrap draws, rng=68325991')
if __name__=='__main__':main()
