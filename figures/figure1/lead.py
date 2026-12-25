"""Page one, from the independent chronological replay and the full Q4 campaign."""
import numpy as np, json,csv,sys
import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from pathlib import Path
p=Path(__file__).resolve().parent
if len(sys.argv)>1:
    r=Path(sys.argv[1])
    def data(f):
        return [json.loads(i) for i in (r/f).read_text().splitlines() if json.loads(i)['rep']>0]
    b=data('cross_run/res/stream_autumn.jsonl')
    main=data('main/cold/autumn_420x420.jsonl')
    v={}
    for m in ['Grid','Strip']:
        rr=[a for a in b if a['method']==m]
        counts={tuple(t['probes'] for t in a['ledger']) for a in rr}
        assert len(rr)==3 and len(counts)==1
        v[m]=list(counts.pop())
    v['runs']=[{k:a[k] for k in ('method','rep','candidate','total','verify','candidates')} for a in main]
    (p/'lead.json').write_text(json.dumps(v,indent=2))
v=json.loads((p/'lead.json').read_text())
mpl.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','DejaVu Serif'],'mathtext.fontset':'stix','font.size':7.55,'axes.linewidth':.52,'xtick.major.size':2.1,'ytick.major.size':2,'axes.labelpad':1.9,'xtick.major.pad':1.45,'ytick.major.pad':1.7,'pdf.fonttype':42,'svg.fonttype':'none','text.color':'#1c2222','hatch.linewidth':.43})
ink='#27363b';rust='#91431d';green='#205a4a';steel='#aecadd';ochre='#e4c894'
x=np.arange(1,31);a,b=np.array(v['Grid']),np.array(v['Strip'])
assert sum(a)==174364 and sum(b)==5563
fig=plt.figure(figsize=(3.335,2.47))
ax=fig.add_axes([.161,.638,.811,.255])
ax.set(yscale='log',ylim=(47,60000),xlim=(.36,30.57),xticks=[1,5,10,15,20,25,30])
ax.set_yticks([100,1000,10000],['100','1k','10k']);ax.minorticks_off()
ax.grid(axis='y',lw=.35,color='#bdbbb6')
ax.vlines(x,b,a,color='#b3b1a9',lw=.76)
ax.plot(x,a,color=rust,marker='^',ms=3.65,mew=.68,mfc='white',lw=.75)
ax.plot(x,b,color=green,marker='o',ms=2.65,mew=.5,lw=.72)
ax.set_ylabel('Witnesses')
ax.set_xlabel('Batch in time order',labelpad=.5)
ax.spines[['right','top']].set_visible(False)
def header(x,y,s):fig.text(x,y,s,fontsize=8.2,ha='left',va='center',weight='bold')
header(.012,.956,'(a)   Q4 market join')
fig.legend([Line2D([],[],color=rust,marker='^',ms=3.6,mew=.7,mfc='white',lw=.75),Line2D([],[],color=green,marker='o',ms=2.7,lw=.75)],['Grid','Strip-7'],loc='center right',bbox_to_anchor=(.996,.956),fontsize=7.6,ncol=2,columnspacing=.8,frameon=False,borderpad=0,handlelength=1.12,handletextpad=.34)
header(.012,.466,'(b)   One bulk join')
fig.legend([Patch(fc=steel,ec=ink,lw=.43,hatch='////'),Patch(fc=ochre,ec=ink,lw=.43),Line2D([],[],color=ink,marker='|',ms=5,lw=.72)],['Build + scan','Verify','Range'],loc='center right',bbox_to_anchor=(.998,.466),fontsize=7.25,ncol=3,columnspacing=.66,frameon=False,borderpad=0,handlelength=1.05,handletextpad=.3)
ax=fig.add_axes([.177,.123,.592,.28])
ax.set(xlim=(0,1450),ylim=(-.56,4.56),xticks=[0,300,600,900,1200])
ax.set_yticks(range(5),['Strip-7','Ends','Grid','CP','Flat'])
ax.spines[['right','top']].set_visible(False);ax.tick_params(axis='y',length=0)
ax.set_xlabel('Total time (ms)',labelpad=.55)
ax.grid(axis='x',lw=.35,color='#ccccc7');ax.set_axisbelow(True)
for i,m in enumerate(['Strip7','Strip0','Grid','CP','cuVSflat']):
    rs=sorted([a for a in v['runs'] if a['method']==m],key=lambda d:d['total'])
    assert len(rs)==5
    q=rs[2];left=1000*q['candidate']; right=1000*q['total']
    ax.barh(i,left,color=steel,ec=ink,lw=.45,height=.62,hatch='////')
    ax.barh(i,right-left,left=left,color=ochre,ec=ink,lw=.45,height=.62)
    a0,a1=rs[0]['total']*1000,rs[-1]['total']*1000
    ax.plot([a0,a1],[i,i],c=ink,lw=.72,marker='|',mew=.62,ms=3.6)
    ax.plot(right,i,'D',ms=2.45,c=ink)
    ax.text(a1+42,i,f'{right:,.0f}',va='center',size=7.2,bbox=dict(fc='white',lw=0,pad=.36),weight='bold' if i==0 else 'normal')
    ax.text(1915,i,f"{q['candidates']:,}",transform=ax.transData,va='center',ha='right',fontsize=7.65,weight='bold' if i==0 else 'normal',color=green if i==0 else ink)
ax.axvline(1480,color='#777774',lw=.5,clip_on=False)
fig.text(.884,.078,'Witnesses',ha='center',va='center',size=7.6)
for ext in ['pdf','png','svg']:fig.savefig(p/('lead.'+ext),dpi=290)
