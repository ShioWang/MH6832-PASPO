from common import *
from collections import defaultdict
from statistics import mean
assert sha(here/'protocol.md') in (here/'protocol.lock').read_text()
groups=defaultdict(list)
for r in read(results/'episodes.csv'):
    key=tuple(r[k]for k in ['vol','rule','arm','seed'])
    groups[key].append(r)
assert len(groups)==24 and all({int(r['path'])for r in rows}==set(range(400)) and len(rows)==400 for rows in groups.values())
vals={}
for key,rows in groups.items():
    vol,rule,arm,s=key
    d=np.load(raw/f's{s}_{arm}_{vol}_{rule}.npz')
    paths=np.load(raw/'test.npz')[vol]
    act=d['actions']
    assert act.shape==(400,13,13)
    for j,r in enumerate(rows):
        w=np.eye(13)[0];wealth=1.;peak=1.;draw=0.;turn=0.;gains=[]
        for i,x in enumerate(act[j]):
            if i:turn+=sum(abs(x-w))/24
            returns=np.r_[0.,paths[j,i+1]]
            g=np.dot(x,returns)+sum(min(0,t)for t in x)*.0025
            gains.append(g)
            wealth*=1+g;peak=max(peak,wealth);draw=max(draw,1-wealth/peak)
            w=x*(1+returns);w/=sum(w)
        assert max(abs(float(r[k])-u) for k,u in [('cum',wealth-1),('mdd',draw),('reward',sum(gains)),('turn',turn),('cash',mean(act[j,:,0].tolist())),('downside2',sum(min(g,0)**2 for g in gains))])<1e-10
    vals[key]=dict(tail=mean(sorted(float(r['cum'])for r in rows)[:20]),**{k:mean(float(r[k])for r in rows) for k in ['cum','mdd','turn','cash','loss','reward','downside2']})
for r in read(results/'summary.csv'):
    key=tuple(r[k]for k in ['vol','rule','arm'])
    assert all(abs(float(r[k])-(v+vals[key+('2',)][k])/2)<1e-12 for k,v in vals[key+('1',)].items())
for r in read(results/'contrasts.csv'):
    key=(r['vol'],r['rule']);a,b=r['comparison'].split('-')
    z=[vals[key+(a,s)][r['metric']]-vals[key+(b,s)][r['metric']]for s in ['1','2']]
    assert abs(mean(z)-float(r['delta']))<1e-12 and float(r['lo'])<=float(r['hi'])
print(now(),'PASS, 24 groups, 9600 episode metrics and paired estimates')

