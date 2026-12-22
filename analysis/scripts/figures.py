"""Regenerate the two vector figures from the included CSV files."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('pdf')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
base=Path(__file__).resolve().parents[1]
figs=base/'figures'
figs.mkdir(exist_ok=True)
def read(key):
 with (base/'data'/(key+'.csv')).open() as f:
  return list(csv.DictReader(f))
methods=['paspo','optlayer','lagrange']
titles=['PASPO','OptLayer PPO','Lagrangian PPO']
colors=['#194e92','#b3510b','#007869']
ink='#182a39'
plt.rcParams.update({'font.size':9.5,'pdf.fonttype':42,'font.family':'DejaVu Sans',
  'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#8d999f','axes.linewidth':.6,
  'axes.titleweight':'bold','axes.titlesize':10,'text.color':ink,'axes.labelcolor':ink,
  'xtick.color':ink,'ytick.color':ink,'xtick.major.size':2.5,'ytick.major.size':2.5})
runs=read('training_curves')
fig,ax=plt.subplots(1,2,figsize=(6.45,2.06))
fig.subplots_adjust(left=.071,right=.976,bottom=.178,top=.719,wspace=.18)
for j,(key,title) in enumerate(zip(['reward','violating_steps_per_episode'],['Mean episode reward','Violating steps per episode'])):
 a=ax[j]
 a.set_title(title,loc='left',pad=5)
 for i,method in enumerate(methods):
  series=[]
  for seed in ['s1','s2','s3'][:2 if i==0 else 3]:
   group=[r for r in runs if r['method']==method and r['seed']==seed]
   assert len(group)==293
   series.append(np.convolve([float(r[key]) for r in group],np.ones(10)/10,'valid'))
  v=np.array(series);steps=np.arange(10,294)*512
  a.fill_between(steps,v.min(0),v.max(0),color=colors[i],alpha=.13,linewidth=0)
  a.plot(steps,v.mean(0),color=colors[i],lw=1.25,ls=['-','--','-.'][i],label=titles[i],zorder=4-i)
 a.grid(axis='y',lw=.45,color='#d2dadd');a.set_axisbelow(True)
 a.set_xticks([0,50000,100000,150000],['0','50k','100k','150k']);a.set_xlim(0,151000)
 if j==0:
  a.set_ylim(.14,.335);a.set_yticks([.15,.20,.25,.30]);a.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
 else:
  a.set_ylim(-.3,8.5);a.set_yticks([0,2,4,6,8]);a.text(149000,1.08,'PASPO and OptLayer overlap at 0',fontsize=8.1,ha='right')
fig.legend(*ax[0].get_legend_handles_labels(),loc='upper center',ncol=3,bbox_to_anchor=(.52,1.03),frameon=False,columnspacing=1.55)
fig.savefig(figs/'training.pdf');plt.close()
changes=read('paired_check')
fig,axes=plt.subplots(1,2,figsize=(6.45,1.49))
fig.subplots_adjust(left=.197,right=.986,bottom=.205,top=.765,wspace=.13)
for j,(a,key,label) in enumerate(zip(axes,['return','tail'],['Mean cumulative return','Mean of the worst 5%'])):
 a.set_title(label,pad=6)
 a.set_xlim(-16,5);a.set_ylim(-.55,2.6)
 a.set_yticks([2,1,0],titles if j==0 else ['']*3)
 a.tick_params(axis='y',length=0)
 a.set_xticks([-15,-10,-5,0,5])
 a.spines['left'].set_visible(False)
 a.axvline(0,c='#657a87',lw=.85)
 a.grid(axis='x',color='#d3d9dd',lw=.45)
 for i,m in enumerate(methods):
  row=next(r for r in changes if r['method']==m and r['metric']==key and r['rule']=='stochastic')
  lo,x,hi=map(float,[row['lower95_pp'],row['stress_minus_base_pp'],row['upper95_pp']])
  a.errorbar([x],[2-i],xerr=[[x-lo],[hi-x]],color=colors[i],fmt='o',ms=4.2,lw=1.5,capsize=3)
  a.text(-3.4 if j==0 else -9.65,2-i,('%+.2f'%x).replace('-','−'),va='center',ha='right' if j==0 else 'left',color=ink,fontsize=9.3)
fig.savefig(figs/'stress.pdf');plt.close()
