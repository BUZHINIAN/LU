"""Original SAW-PRNet drawings, with synchronized figure numbers for the network edition."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Circle
from matplotlib.lines import Line2D
import csv,shutil
from prepare import HERE,I,read
from saw_prnet import descriptors
S=HERE/'saw_prnet'
D=HERE.parent/'SAW-PRNet'/'figures'
D.mkdir(parents=True,exist_ok=True)
for f in (HERE.parent/'figures').glob('Fig*.*'):
    target=f.name
    if f.stem.startswith('Fig4_') and f.stem[5:].isdigit() and int(f.stem[5:])>1:
        target='Fig4_'+str(int(f.stem[5:])+1)+f.suffix
    shutil.copyfile(f,D/target)
ink='#162d44';blue='#145f9b';green='#087665';red='#bb4826';gold='#fff1c3';lilac='#f0edfa'
plt.rcParams.update({'font.family':'Times New Roman','font.size':12.5,'axes.titlesize':13.5,
'axes.titlepad':8,'pdf.fonttype':42,'svg.fonttype':'none','axes.edgecolor':ink,'text.color':ink,'xtick.direction':'in','ytick.direction':'in'})
def save(fig,name):
    for ext in ('png','svg','pdf'):
        fig.savefig(D/(name+'.'+ext),dpi=380,bbox_inches='tight',pad_inches=.05)
    plt.close(fig)
def arch():
    fig,ax=plt.subplots(figsize=(12,6.25))
    ax.set_xlim(0,1200);ax.set_ylim(625,0);ax.axis('off')
    fig.subplots_adjust(0,0,1,1)
    def box(x,y,w,h,t,fc='#e9f3fd',ec='#446781',fs=14,ls='solid'):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=8',lw=1.3,facecolor=fc,edgecolor=ec,linestyle=ls))
        if t:ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,linespacing=1.2)
    def arrow(*args,col=ink,ls='solid'):
        xs,ys=args[0::2],args[1::2]
        if len(xs)>2:ax.plot(xs[:-1],ys[:-1],c=col,lw=1.4,ls=ls)
        ax.annotate('',xy=(xs[-1],ys[-1]),xytext=(xs[-2],ys[-2]),arrowprops=dict(arrowstyle='-|>',mutation_scale=12,lw=1.4,color=col,ls=ls,shrinkA=0,shrinkB=0))
    def title(x,y,t):ax.text(x,y,t,va='center',ha='left',fontsize=16,fontweight='bold')
    def node(x,y,t):
        ax.add_patch(Circle((x,y),17,fc='white',ec=ink,lw=1.5,zorder=4));ax.text(x,y,t,fontsize=20,ha='center',va='center',zorder=5)
    title(12,19,'(a)  SAW-PRNet')
    ca=np.load(I/'cache.npz');w=ca['meas_x'][next(i for i,r in enumerate(read(I/'sites.csv')) if r['scan']=='20261109/take03' and int(r['site_id'])==101)].reshape(-1)
    box(10,84,146,113,'','white')
    ax.plot(np.linspace(19,148,len(w)),124-28*w/abs(w).max(),c=blue,lw=1.05)
    ax.text(83,176,'A-scan',ha='center',fontsize=14)
    box(211,47,157,62,'Peak frequency\n120–220 MHz')
    box(487,47,191,62,'Cubic calibration',gold)
    arrow(156,140,185,140,185,78,211,78)
    arrow(368,78,487,78);ax.text(425,65,'fₚ',ha='center',fontsize=16)
    arrow(678,78,1052,78);ax.text(844,66,'Initial thickness   h₀',ha='center',fontsize=14)
    box(211,176,157,65,'Signal features\n81 + 64','#e9f6ee',green)
    arrow(185,140,185,208,211,208)
    ax.plot(185,140,'o',c=ink,ms=4)
    box(487,177,191,63,'Matched reference','#f4f8fc',blue)
    arrow(414,78,414,208,487,208,col=blue)
    ax.plot(414,78,'o',c=blue,ms=4)
    arrow(290,109,290,176,col=blue)
    node(745,284,'−');arrow(368,208,386,208,386,284,728,284,col=green)
    arrow(678,208,745,208,745,267,col=blue)
    box(815,244,175,80,'Residual network\n(b)',lilac,'#755295')
    arrow(762,284,815,284)
    node(1070,78,'+');arrow(990,284,1070,284,1070,95)
    ax.text(1082,188,'Δh',va='center',fontsize=16)
    box(1110,48,84,60,'ĥ (μm)',gold);arrow(1087,78,1110,78)
    box(487,123,191,33,'Training nodes','white',blue,12.5,'--')
    arrow(582,156,582,177,col=blue,ls='--')
    ax.text(573,269,'Measured features',ha='center',fontsize=13,color=green)
    ax.plot([10,1192],[352,352],lw=.9,c='#acc1ce')
    title(12,379,'(b)  Peak-referenced correction')
    box(10,414,259,70,'Spectral difference\n81 frequencies','#e8f2fc',blue)
    box(10,536,259,70,'Envelope correlation difference\n64 lags','#e8f6ef',green,13)
    for y,v,col,fill in [(449,81,blue,'#e8f2fc'),(571,64,green,'#e8f6ef')]:
        arrow(269,y,315,y,col=col)
        box(315,y-32,198,64,'Linear + tanh\n'+str(v)+' → 12',fill,col)
        arrow(513,y,548,y,548,490 if y==449 else 530,588,490 if y==449 else 530,col=col)
    box(588,466,152,88,'Concatenate\n24',gold)
    arrow(740,510,786,510)
    box(786,475,161,70,'Linear + tanh\n24 → 8',lilac,'#755295')
    arrow(947,510,991,510)
    box(991,475,121,70,'Linear\n8 → 1',lilac,'#755295')
    arrow(1112,510,1152,510)
    ax.text(1174,510,'Δh',ha='center',va='center',fontsize=16)
    ax.text(892,592,'Bias-free layers    ·    Zero difference gives zero correction',ha='center',fontsize=13)
    save(fig,'Fig4_2')
if __name__=='__main__':arch()
def plot_results():
    col=lambda rows,k: np.array([float(r[k]) for r in rows])
    metrics=read(S/'metrics.csv')
    agg={(r['model'],r['condition']):float(r['mae']) for r in metrics}
    keys=['cubic','os_attachment_mix','global','spectrum','envelope','both']
    labs=['Cubic','OS-block','Mean ref.','Spectrum','Envelope','SAW-PRNet']
    colors=[ink,'#cb8843','#8466a0','#597e9d','#639f9a',green]
    sel=[r for fold in range(1,6) for r in read(S/f'fold{fold}.csv') if r['condition']=='noise_jitter']
    h=col(sel,'h_um')
    truth=np.unique(h)
    def panel(titles):
        fig,axes=plt.subplots(2,2,figsize=(10,7.25),layout='constrained')
        fig.get_layout_engine().set(w_pad=.08,h_pad=.085)
        for i,(title,a) in enumerate(zip(titles,axes.flat)):
            a.set_title('('+chr(97+i)+') '+title)
            a.grid(axis='y',color='#d6e2e9',lw=.52);a.set_axisbelow(True)
            a.tick_params(top=True,right=True)
        return fig,axes.flatten()
    fig,(a,b,c,d)=panel(['Combined perturbations','Error by thickness','Correction vs. target','Other conditions'])
    vals=[agg[k,'noise_jitter'] for k in keys]
    a.barh(range(6),vals,color=colors,height=.64)
    a.set_yticks(range(6),labs,fontsize=11)
    a.invert_yaxis();a.set_xlim(0,.073);a.set_xlabel('MAE (μm)')
    for j,y in enumerate(vals):a.text(y+.001,j,f'{y:.4f}',va='center',fontsize=10.6)
    def pred(k):
        return col(sel,'cubic')[:,None] if k=='cubic' else np.column_stack([col(sel,k+'_'+str(seed)) for seed in (42,2026,3407)])
    for i,mk in zip([0,1,-1],['o','^','s']):
        err=np.abs(pred(keys[i])-h[:,None])
        b.plot(truth,[err[h==t].mean() for t in truth],mk+'-',ms=4,mfc='white',color=colors[i],label=labs[i])
    b.set(xlabel='Film thickness (μm)',ylabel='MAE (μm)',ylim=(0,.091));b.legend(loc='upper center',frameon=False,ncol=3,handlelength=1,columnspacing=.75,fontsize=10)
    tr=h-col(sel,'cubic');pr=pred('both').mean(1)-col(sel,'cubic')
    c.plot([-.14,.14],[-.14,.14],'--',color=ink,lw=1.1)
    c.scatter(tr,pr,s=11,alpha=.72,c=green);c.set(xlabel='Target correction (μm)',ylabel='Predicted correction (μm)',xlim=(-.14,.14),ylim=(-.14,.14))
    for j,k in enumerate(['cubic','both']):
        d.bar(np.arange(5)+(j-.5)*.35,[agg[k,t] for t in ['nominal','shift','dilation','noise20','spot10']],width=.35,color=[ink,green][j],label=['Cubic','SAW-PRNet'][j])
    d.set_xticks(range(5),['Clean','Shift','Scaling','Noise','10 μm'],fontsize=11)
    d.set(ylabel='MAE (μm)',ylim=(0,.089));d.legend(loc='upper left',frameon=False,fontsize=11)
    save(fig,'Fig4_11')
    sites=[r for r in read(S/'site_diagnostics.csv') if r['scan']=='20261109/take03']
    fig,(a,b,c,d)=panel(['Peak-centred spectra','Envelope autocorrelation','Feature mismatch','Unfiltered estimates'])
    cache=np.load(I/'cache.npz')
    idx=[j for j,r in enumerate(read(I/'sites.csv')) if r['scan']=='20261109/take03']
    peak=cache['meas_f'][idx]
    z=descriptors(cache['meas_x'][idx],peak)
    from saw_prnet import difference
    ref=np.load(S/'cv0/both.npz')
    est=z-difference(z,peak,ref['pk'],ref['feat'])
    for aa,xx,xxlab,k in [(a,np.arange(-40,41),'Offset from peak (MHz)',slice(0,81)),(b,np.arange(1,65)*120/128,'Lag (ns)',slice(81,145))]:
        for zz,clr,l in [(z,blue,'Measured'),(est,red,'Reference')]:
            lo,me,up=np.percentile(zz[:,k],[25,50,75],axis=0)
            aa.fill_between(xx,lo,up,color=clr,alpha=.15);aa.plot(xx,me,c=clr,lw=1.7,label=l)
        aa.set(xlabel=xxlab,ylabel='Relative amplitude' if aa==a else 'Normalized correlation')
        aa.legend(frameon=False,fontsize=10.5,loc='upper right')
    pos=col(sites,'x_mm')
    c.plot(pos,col(sites,'ratio'),color=blue,lw=.95);c.axhline(1,ls='--',color=red,label='Training maximum')
    c.set(xlabel='Scan position (mm)',ylabel='Normalized distance ratio',ylim=(0,30));c.legend(frameon=False,fontsize=10.5)
    for k,l,colr in [('gmm','Global matrix',ink),('cubic','Cubic',red),('raw_sa','SAW-PRNet',green)]:
        d.plot(pos,col(sites,k),c=colr,lw=.98,label=l)
    d.set(xlabel='Scan position (mm)',ylabel='Estimated thickness (μm)',ylim=(6.35,8.02))
    d.legend(frameon=False,loc='upper right',fontsize=10)
    save(fig,'Fig5_11')
if __name__=='__main__':plot_results()
