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

D=HERE/'audit'
figs=HERE.parent/'figures'
def init(n):
    fig,axes=plt.subplots(n,2,figsize=(9.5,3.17*n+.48))
    fig.subplots_adjust(left=.09,right=.98,top=.955,bottom=.132 if n==2 else .102,hspace=.55,wspace=.30)
    for a in axes.flat:
        a.tick_params(direction='in',right=True,top=True)
        a.set_axisbelow(True);a.grid(axis='y',lw=.55,color='#dbe3eb')
    return fig,axes.flatten()
def finish(fig,ax,key):
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.53,.012),fontsize=11.5)
    for ext in ['png','svg','pdf']:fig.savefig(figs/(key+'.'+ext),dpi=350,bbox_inches='tight',pad_inches=.06)
    plt.close(fig)
rows=read(out/'by_thickness.csv')
fig,axes=init(3)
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

duration=read(D/'duration.csv');comp=read(D/'paired.csv')
def get(model,cond):
    return float(next(t['mae'] for t in comp if t['model']==model and t['condition']==cond))
for i,model in enumerate(models[1:],1):
    sel=[t for t in duration if model==t['model']+'_aug' and t['condition']=='noise_jitter']
    for a,key in zip(axes[2:4],['train','mae']):
        xx=[int(t['step']) for t in sel];yy=[float(t[key]) for t in sel]
        a.plot(xx,yy,marker='os^D'[i],color=colors[i],ms=4,mfc='white')
        a.set(xlabel='Updates',ylabel='MAE (μm)',xticks=[0,2000,4000,6000])
for a in axes[2:4]:a.axvline(2000,ls=':',color='gray',lw=1)
axes[2].set_yscale('log');axes[2].set_title('(c) Training error')
axes[3].axhline(get('cubic','noise_jitter'),ls='--',color=colors[0]);axes[3].set_title('(d) Combined perturbations')
a,b=axes[4:]
for i,model in enumerate(models):
    xx=np.arange(4)+(i-1.5)*.18
    a.bar(xx,[get(model,k) for k in ['dilation','noise_only','jitter_only','noise_jitter']],width=.17,color=colors[i])
a.set_xticks(range(4),['Scaling','+ Noise','+ Jitter','+ Both']);a.set(ylabel='MAE (μm)',title='(e) Time scaling and added disturbances')
for i,model in enumerate(models[1:],1):
    b.plot([0,1],[get(model,'noise_jitter'),get(model.replace('_aug','_mix'),'noise_jitter')],marker='os^D'[i],ms=6,mfc='white',color=colors[i])
b.axhline(get('cubic','noise_jitter'),ls='--',color=colors[0]);b.set(xlim=(-.2,1.2),ylabel='MAE (μm)',title='(f) Training data')
b.set_xticks([0,1],['Frequency shifts','Mixed perturbations'])
finish(fig,axes[0],'Fig4_9')
fig,(a,b,c,d)=init(2)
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

sites=read(D/'nominal_sites.csv')
rows=[t for t in sites if t['scan']=='20261109/take03' and t['model']=='conditional_011_um']
q=np.loadtxt(HERE/'plotdata/实验200位置候选频峰.csv',skiprows=1,delimiter=',')
assert np.allclose([float(t['x_mm']) for t in rows],q[:,1])
err=np.array([float(t['absolute_um']) for t in rows])
c.scatter(q[:,1],err,s=11,color='#436481')
c.annotate('Site 2',xy=(.025,err[1]),xytext=(.85,.70),arrowprops=dict(arrowstyle='->',color='#172e4d'))
c.set(xlabel='Scan position (mm)',ylabel='Absolute error (μm)',title='(c) Global matrix estimates vs. 7 μm')
z=np.array_split(np.argsort(q[:,5]),4)
avg=[np.mean(err[g]) for g in z]
d.bar(range(4),avg,width=.6,color='#436481')
for j,k in enumerate(avg):d.text(j,k+.004,f'{k:.4f}',ha='center',fontsize=10.5)
d.set_xticks(range(4),['Q1','Q2','Q3','Q4'])
d.set(xlabel='Peak range quartile',ylabel='MAE vs. 7 μm (μm)',title='(d) Window sensitivity',ylim=(0,.16))
finish(fig,a,'Fig5_10')
