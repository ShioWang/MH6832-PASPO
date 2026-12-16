"""Aggregate portfolio metrics, failures, paired deltas and path bootstrap intervals."""
import csv,json
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent;raw=here/'raw';out=here/'results'
def save(file,rows):
    with (out/file).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def cvar(r):
    return np.partition(r,19,axis=-1)[...,:20].mean(-1)
market=np.load(raw/'market.npz')
anchors=np.load(raw/'anchors.npy')
save('fixed_weights.csv',[dict(seed=i+1,**{f'w{j}':x for j,x in enumerate(w)})for i,w in enumerate(anchors)])
rng=np.random.default_rng(3156832)
ix=rng.integers(0,400,(10000,400),dtype=np.int32)
episodes=[];per=[];summary=[];pairs=[];changes=[];issues=[];feeimpact=[]
arms=[0,25,50,75,100]
main=['cum','reward','cvar05','mdd','turnover','fees_over_initial','mean_gross_step_sum','p05','median','loss_share']
counts=['episodes','steps','linear_violations','negative_steps','over_one_steps','budget_errors','violating_steps','lp_failures','proposal_violations']
maxima=['max_linear_excess','max_budget_error']
def boot_tail(x):
    z=np.empty(len(ix))
    for k in range(0,len(ix),500):
        z[k:k+500]=cvar(x[:,ix[k:k+500]]).mean(0)
    return z
for v in [1,1.5]:
    R=np.pad(market[f'k{v}'][:,1:],((0,0),(0,0),(1,0)))
    allret={}
    for bp in [0,10]:
        ret={};tails={};V={};T={}
        for pct in arms:
            sample=[];cum_list=[];turn_list=[]
            for s in [1,2]:
                d=np.load(raw/f's{s}_v{v}_bp{bp}_a{pct}.npz')
                x=d['executed'];y=d['proposal'];A=d['A'];b=d['b']
                assert x.shape==(400,13,13) and np.isfinite(x).all() and np.isfinite(y).all()
                drift=x*(1+R);drift/=drift.sum(-1,keepdims=True)
                prev=np.roll(drift,1,axis=1);prev[:,0]=np.eye(13)[0]
                turn=abs(x[:,1:]-prev[:,1:]).sum(-1).mean(-1)/2
                fee=abs(x[...,1:]-prev[...,1:]).sum(-1)*bp/10000
                gross=(x*R).sum(-1)
                g=gross-fee-(-x).clip(min=0).sum(-1)*.03/12
                np.testing.assert_allclose(fee,d['fees'],atol=1e-12,rtol=0)
                np.testing.assert_allclose(g,d['gain'],atol=1e-12,rtol=0)
                nav=np.c_[np.ones(len(x)),(1+g).cumprod(1)]
                paid=(nav[:,:-1]*fee).sum(-1)
                cum=nav[:,-1]-1
                mdd=(1-nav/np.maximum.accumulate(nav,axis=1)).max(1)
                residual=(x@A.T-b).max(-1).clip(min=0)
                linear=residual>1e-3
                budget=abs(x.sum(-1)-1);badbudget=budget>1e-3
                negative=x.min(-1)<-1e-3;over=x.max(-1)>1.001
                anybad=linear|badbudget|negative|over
                proposal=((y@A.T-b).max(-1)>.001)|(abs(y.sum(-1)-1)>.001)|(y.min(-1)<-.001)|(y.max(-1)>1.001) if pct else np.zeros_like(linear)
                key=dict(vol=v,fee_bp=bp,dynamic_pct=pct,seed=s)
                for i,j in np.argwhere(anybad|proposal):
                    issues.append(dict(**key,path=int(i),step=int(j)+1,linear=residual[i,j],budget=budget[i,j],min_weight=x[i,j].min(),proposal_bad=proposal[i,j]))
                for i in range(400):
                    episodes.append(dict(**key,path=i,cum=cum[i],reward=g[i].sum(),mdd=mdd[i],turnover=turn[i],fees_over_initial=paid[i],violation_steps=int(anybad[i].sum()),max_linear_excess=residual[i].max()))
                rec=dict(**key,cum=cum.mean(),reward=g.sum(1).mean(),cvar05=cvar(cum),mdd=mdd.mean(),turnover=turn.mean(),fees_over_initial=paid.mean(),mean_gross_step_sum=gross.sum(1).mean(),p05=np.quantile(cum,.05),median=np.median(cum),loss_share=(cum<0).mean(),episodes=len(cum),steps=linear.size,linear_violations=int(linear.sum()),negative_steps=int(negative.sum()),over_one_steps=int(over.sum()),budget_errors=int(badbudget.sum()),violating_steps=int(anybad.sum()),lp_failures=len(d['failed']),proposal_violations=int(proposal.sum()),max_linear_excess=residual.max(),max_budget_error=budget.max(),min_weight=x.min())
                sample.append(rec);per.append(rec);cum_list.append(cum);turn_list.append(turn)
            totals=dict(vol=v,fee_bp=bp,dynamic_pct=pct,**{k:np.mean([r[k]for r in sample]) for k in main},**{k:sum(r[k]for r in sample) for k in counts},**{k:max(r[k]for r in sample)for k in maxima},min_weight=min(r['min_weight']for r in sample))
            summary.append(totals);V[pct]=totals
            ret[pct]=np.stack(cum_list);T[pct]=np.stack(turn_list)
            allret[bp,pct]=ret[pct]
            tails[pct]=boot_tail(ret[pct])
            print(v,bp,pct,*(round(totals[c]*100,3)for c in ['cum','cvar05','mdd','turnover','fees_over_initial']),totals['violating_steps'],totals['lp_failures'],totals['proposal_violations'],flush=True)
        for p,ref in [(a,b) for a in (25,50,75) for b in (0,100)]+[(100,0)]:
            delta=ret[p]-ret[ref];d=delta.mean(0);dt=(T[p]-T[ref]).mean(0)
            lo,hi=np.quantile(d[ix].mean(-1),[.025,.975])
            ltail,htail=np.quantile(tails[p]-tails[ref],[.025,.975])
            maincase=(bp==0 and v==1.5 and p==50)
            key=dict(primary=int(maincase),vol=v,fee_bp=bp,dynamic_pct=p,reference_pct=ref)
            pairs.append(dict(**key,cum_delta=d.mean(),lo95=lo,hi95=hi,seed1=delta[0].mean(),seed2=delta[1].mean(),win_share=(d>0).mean(),tail_delta=V[p]['cvar05']-V[ref]['cvar05'],tail_lo=ltail,tail_hi=htail,turn_delta=dt.mean(),mdd_delta=V[p]['mdd']-V[ref]['mdd']))
            if p==50:
                for i in range(400):
                    changes.append(dict(**key,path=i,delta_seed1=delta[0,i],delta_seed2=delta[1,i],mean_delta=d[i]))
    for pct in arms:
        d=(allret[10,pct]-allret[0,pct]).mean(0)
        feeimpact.append(dict(vol=v,dynamic_pct=pct,cost_scenario_minus_free=d.mean(),**dict(zip(['lo','hi'],np.quantile(d[ix].mean(-1),[.025,.975])))))
assert len(episodes)==16000 and len(per)==40 and len(pairs)==28
save('per_episode.csv',episodes);save('per_seed.csv',per);save('all_groups.csv',summary);save('paired_comparisons.csv',pairs);save('half_by_path.csv',changes);save('cost_sensitivity.csv',feeimpact)
(out/'exceptions.json').write_text(json.dumps(issues,indent=2,default=float))
print(json.dumps([p for p in pairs if p['primary']],indent=2))
