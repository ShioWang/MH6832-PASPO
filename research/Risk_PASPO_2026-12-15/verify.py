from common import *
sys.path.insert(0,str(Path(os.environ.get('PASPO_ROOT',Path.home()/'Projects/paspo'))/'financial-markets-gym'))
from financial_markets_gym.envs.financial_markets_env import FinancialMarketsEnv,EnvModeTrajectory
class Replay(FinancialMarketsEnv):
    def get_np_asset_return_data(self,np_array,trajectory_id,time_step):
        return self.path[None,time_step+1,:]

def check_market():
    meta=json.loads((here/'manifest.json').read_text())
    for key,h in meta['sha256'].items():
        f=here/key.split('/',1)[1] if key.startswith('Risk_PASPO') else pkg/key.split('Groupwork_Code/')[1]
        assert sha(f)==h,key
    cfg=json.loads(market_file().read_text())
    mu,cov,P,p0=[np.array(cfg['model.'+k+'_']) for k in ('means','covars','transmat','startprob')]
    all_z=set()
    for s in (1,2,0):
        seed,n=(68324000+s,1600) if s else (68324991,400)
        d=np.load(raw/(f'train{s}.npz' if s else 'test.npz'))
        rng=np.random.default_rng(seed)
        st,z=d['states'],d['z']
        np.testing.assert_array_equal(st[:,0],rng.choice(2,n,p=p0))
        for j in range(1,14):
            np.testing.assert_array_equal(st[:,j],(rng.random((n,1))>P[st[:,j-1]].cumsum(1)).sum(1))
        np.testing.assert_array_equal(z,rng.standard_normal((n,14,12)))
        all_z.update(q.tobytes()for q in z)
        for vol,k in [('normal',1.),('stress',1.5)]:
            if s and k>1:continue
            np.testing.assert_allclose(d[vol],mu[st]+k*(np.linalg.cholesky(cov)[st]@z[...,None])[...,0],rtol=0,atol=1e-12)
    assert len(all_z)==3600
    old=here.parent/'Boundary_Study_2026-12-15'
    for f in [pkg/'stress_data/paths.npz',old/'paths_20261215.npz',old/'hybrid_study/raw/market.npz',old/'info_ablation/raw/market.npz']:
        if not f.is_file() or 'z' not in np.load(f).files:continue
        a=np.load(f)['z']
        assert not any(q.tobytes() in all_z for q in a)
        print('checked disjoint',f.name,a.shape,sha(f))

def check_one(f,paths,train,s,arm):
    with np.load(f) as d:
        a=d['actions'].reshape(-1,13,13)
        bad,v=safety(a,d['A'],d['b'])
        assert a.shape==(len(paths),13,13) and np.isfinite(a).all()
        gains=(a[:,:,1:]*paths[:,1:]).sum(-1)-np.maximum(-a,0).sum(-1)*.03/12
        rows=read(logs/f's{s}_{arm if arm!="base" else "plain"}.csv')
        assert len(rows)==40 and all(int(item['samples'])==520*(i+1)for i,item in enumerate(rows))
        fails=-1
        if train:
            assert len(set(row['filter_count']for row in rows))==1
            oldlog=logs/'attempt2'/f's{s}_{arm}.csv'
            if oldlog.exists():
                old=read(oldlog)
                print('previous prefix',s,arm,len(old),sum(r['end_hash']==q['end_hash'] for r,q in zip(rows,old)))
            for i,row in enumerate(rows):
                g=gains[40*i:40*i+40]
                assert np.isfinite([float(v)for k,v in row.items() if not k.endswith('_hash')]).all()
                assert max(float(row[k])for k in ('lp_error','entropy_error'))<.001
                assert hashlib.sha256(a[i*40:i*40+40].tobytes()).hexdigest()==row['action_hash']
                assert int(row['violations'])==bad[i*40:i*40+40].sum()
                for k,u in [('reward',g.sum(1).mean()),('cum',((1+g).prod(1)-1).mean()),('shaped',(g-10*(arm=='risk')*np.minimum(g,0)**2).sum(1).mean())]:
                    assert abs(float(row[k])-u)<1e-6
                if (i+1)%10==0:
                    with np.load(wt/f's{s}_{arm}_{i+1}.npz')as w:
                        assert hashlib.sha256(b''.join(w[k].tobytes() for k in sorted(w.files))).hexdigest()==row['end_hash']
        else:
            assert str(d['net_hash'])==(rows[0]['start_hash'] if arm=='base' else rows[-1]['end_hash'])
            np.testing.assert_allclose(gains,d['gain'],rtol=0,atol=1e-12)
            fails=len(d['failed'])
    mx=0.
    for i,env.path in enumerate(paths):
        env.env_mode_trajectory=EnvModeTrajectory.NORMAL
        env.reset();env.env_mode_trajectory=EnvModeTrajectory.PRESAMPLED
        env.current_sampled_output=np.r_[0.,env.path[0]]
        nav=100.
        for t,x in enumerate(a[i]):
            obs2,r,done,_=env.step(x)
            nav*=1+gains[i,t]
            assert done==(t==12)
            mx=max(mx,abs(r-gains[i,t]),abs(nav-obs2[0])/100)
    assert mx<1e-9
    print(now(),f.stem,'episodes',len(a),'error',mx,'violations',bad.sum(),'LP failures',fails,flush=True)
    return dict(group=f.stem,episodes=len(a),steps=len(a)*13,max_error=mx,violations=int(bad.sum()),max_linear_excess=v.max(),max_sum_error=abs(a.sum(-1)-1).max(),min_weight=a.min(),max_weight=a.max(),lp_failures=fails,sha256=sha(f))
if __name__=='__main__':
    check_market()
    env=Replay(seed=2,env_mode='TRAINING',env_mode_trajectory='NORMAL',include_cash_asset=True,include_unobservable_market_state_information_for_evaluation=False,one_sided_spread_fee=0,data_set_name='model_parameter_data_set_G_markov_states_2_12')
    audit=[]
    for s in (1,2):
        x,y=[read(logs/f's{s}_{arm}.csv') for arm in ['plain','risk']]
        assert all(x[0][k]==y[0][k] for k in ['start_hash','action_hash','filter_count'])
        assert len({x[0]['start_hash'],x[-1]['end_hash'],y[-1]['end_hash']})==3
        for arm in ['plain','risk']:
            audit.append(check_one(raw/f'train_actions_s{s}_{arm}.npz',np.load(raw/f'train{s}.npz')['normal'],True,s,arm))
    save(results/'train_check.csv',audit)
    for rule in ['mode','sample']:
        for arm in ['base','plain','risk']:
            for s in (1,2):
                for vol in ['normal','stress']:
                    f=raw/f's{s}_{arm}_{vol}_{rule}.npz'
                    while '--wait' in sys.argv and (not f.exists() or time.time()-f.stat().st_mtime<.5):
                        if 'Traceback' in (logs/'test.log').read_text():raise RuntimeError('check test.log')
                        time.sleep(2)
                    audit.append(check_one(f,np.load(raw/'test.npz')[vol],False,s,arm))
    assert len(audit)==28 and sum(r['steps']for r in audit)==208000
    save(results/'verification.csv',audit)
    print(now(),'PASS',len(audit),max(r['max_error']for r in audit))
