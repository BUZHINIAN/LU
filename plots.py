"""Publication plots for the three Fig. 4.6 encoders, exported to SVG, PDF and PNG."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from prepare import read,HERE
import numpy as np
plt.rcParams.update({'font.family':'Times New Roman','font.size':10.5,
    'axes.linewidth':.85,'axes.titlepad':8,'axes.titlesize':11.5,'pdf.fonttype':42,'svg.fonttype':'none'})
out=HERE/'figure46'
models=['cubic','tsla_attachment_aug','os_attachment_aug','wavelet_attachment_aug']
names=['Cubic','ASB + ICB','OS-block','Adaptive wavelet']
colors=['#263344','#1966AC','#CC4B25','#00826B']
def init():
    fig,axes=plt.subplots(1,2,figsize=(9.4,4.1))
    fig.subplots_adjust(left=.092,right=.984,top=.90,bottom=.26,wspace=.31)
    for a in axes:
        a.tick_params(direction='in',right=True,top=True)
        a.set_axisbelow(True);a.grid(axis='y',lw=.55,color='#dbe3eb')
    return fig,axes
def finish(fig,ax,key):
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.51,.005),fontsize=10.3)
    for ext in ['png','svg','pdf']:fig.savefig(out/(key+'.'+ext),dpi=400,bbox_inches='tight',pad_inches=.05)
    plt.close(fig)
rows=read(out/'by_thickness.csv')
fig,axes=init()
for a,cond,title in zip(axes,['shift','dilation'],['(a) Carrier shift','(b) Time scaling']):
    for j,model in enumerate(models):
        sub=sorted((v for v in rows if v['condition']==cond and v['model']==model),key=lambda r:float(r['h_um']))
        x,y=np.array([[float(v['h_um']),float(v['MAE_um'])] for v in sub]).T
        assert len(x)==20
        a.plot(x,y,lw=1.35,marker='os^D'[j],mfc='white',mew=1.05,ms=4.4,color=colors[j],label=names[j])
    a.set_xlim(5.94,8.06);a.set_xticks(np.arange(6,8.1,.5))
    if cond=='shift':
        a.set_yscale('log');a.set_ylim(.00055,.105)
    else:
        a.set_ylim(bottom=0,top=max(.075,max(line.get_ydata().max() for line in a.lines)*1.09))
    a.set_title(title);a.set_xlabel('Film thickness (μm)');a.set_ylabel('Mean absolute error (μm)')
    a.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'))
finish(fig,axes[0],'Fig4_9')
fig,(a,b)=init()
rows=read(out/'scan_summary.csv')
records=read(out/'site_estimates.csv')
for j,model in enumerate(models):
    sub=sorted((v for v in rows if v['model']==model),key=lambda r:r['scan'])
    q1,m,q3=np.array([[float(v[s]) for s in ['Q1_um','median_um','Q3_um']] for v in sub]).T
    a.errorbar(np.arange(4)+(j-1.5)*.167,m,yerr=[m-q1,q3-m],lw=1.3,ls='none',capsize=3,marker='os^D'[j],
               mfc='white',ms=5.1,mew=1.05,color=colors[j],label=names[j])
    if j:
        y=np.sort([float(v[model+'_seed_sd']) for v in records if v['scan']=='20261109/take03'])
        assert len(y)==200
        b.step(y,np.arange(1,201)/200,color=colors[j],where='post',lw=1.65)
a.set_xticks(range(4),['Nov 8 (2)','Nov 9 (3)','Nov 10 (1)','Nov 10 (4)'],fontsize=9)
a.set_xlim(-.5,3.5);a.set_ylim(6.05,7.49);a.set_ylabel('Estimated thickness (μm)')
a.set_xlabel('Scan date and run');a.set_title('(a) Scan medians')
b.set_xlabel('SD across three seeds (μm)');b.set_xlim(left=0);b.set_ylim(0,1.04);b.set_ylabel('Cumulative fraction of sites')
b.set_title('(b) Seed variability')
finish(fig,a,'Fig5_10')
