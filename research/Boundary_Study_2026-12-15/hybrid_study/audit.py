"""Independently check the summary, paired contrasts, price/fee feedback and workbook."""
import csv,hashlib,json,zipfile,xml.etree.ElementTree as et
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
def table(n):
    with (here/'results'/f'{n}.csv').open() as f:return list(csv.DictReader(f))
Z=table('per_episode');P=table('paired_comparisons');C=table('all_groups');V=table('verification')
assert len(Z)==16000 and len(P)==28 and len(C)==20 and len(V)==40
for v in V:assert hashlib.sha256((here/'raw'/(v['group']+'.npz')).read_bytes()).hexdigest()==v['sha256']
ret={};changes=[]
for r in C:
    k,b,a=[r[t]for t in ['vol','fee_bp','dynamic_pct']]
    ids=[];rows=[]
    for s in ['1','2']:
        sel=[q for q in Z if q['seed']==s and q['vol']==k and q['fee_bp']==b and q['dynamic_pct']==a]
        assert [int(t['path']) for t in sel]==list(range(400))
        ids.append([float(o['cum']) for o in sel])
        rows.extend(sel)
        if b=='10' and a!='0':
            get=lambda bp:np.load(here/'raw'/f's{s}_v{k}_bp{bp}_a{a}.npz')['executed']
            delta=np.abs(get('10')-get('0')).max(-1)
            assert delta[:,0].max()<1e-9
            changes.append(int((delta[:,1:]>1e-7).sum()))
    ret[k,b,a]=np.array(ids)
    np.testing.assert_allclose(float(r['cvar05']),np.mean([np.mean(sorted(w)[:20]) for w in ids]),atol=1e-12)
    for j in ['cum','reward','mdd','turnover','fees_over_initial']:
        np.testing.assert_allclose(float(r[j]),sum(float(q[j]) for q in rows)/800,rtol=0,atol=1e-12)
    assert int(r['violating_steps'])==sum(int(o['violation_steps']) for o in rows)
for q in P:
    k,b,a,r=(q[x]for x in ['vol','fee_bp','dynamic_pct','reference_pct'])
    z=ret[k,b,a]-ret[k,b,r]
    np.testing.assert_allclose([z.mean(),*z.mean(1),(z.mean(0)>0).mean()],[float(q[t])for t in ['cum_delta','seed1','seed2','win_share']],atol=1e-12)
    if q['primary']=='1':
        assert (float(k),int(b),int(a))==(1.5,0,50)
        ix=np.random.default_rng(3156832).integers(0,400,(10000,400),dtype=np.int32)
        np.testing.assert_allclose(np.percentile(z.mean(0)[ix].mean(-1),[2.5,97.5]),[float(q['lo95']),float(q['hi95'])],atol=1e-12)
with zipfile.ZipFile(next(here.glob('*.xlsx'))) as x:
    assert x.testzip() is None
    for j,rows in enumerate([11,23,43,31,13,5,16003],1):
        root=et.fromstring(x.read('xl/worksheets/sheet%d.xml'%j))
        n=int(root.find('{*}sheetData')[-1].get('r'))
        assert n==rows,(j,n,rows)
print('All 40 hashes, 16000 episode records, 20 groups, 28 contrasts, both primary intervals, 7 Excel sheets checked.')
print('Fee feedback: post-initial decisions with change > 1e-7:',sum(changes),'of',len(changes)*400*12)
print('Largest environment discrepancy:',max(float(r['max_error']) for r in V))
print('Executed violations, proposal violations, LP failures:',[sum(int(t[c])for t in C)for c in ['violating_steps','proposal_violations','lp_failures']])
print('Max linear excess and sum error:',[max(float(t[c])for t in C)for c in ['max_linear_excess','max_budget_error']])

