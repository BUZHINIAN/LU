"""Render diagnostics from all fixed evaluations, without smoothing or best-step selection."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
O=P.parent/'测厚精简稿_20261214'/'figures'
O.mkdir(parents=True,exist_ok=True)
def read(x):
    with x.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(fig,name):
    for ext in ['png','pdf','svg']:
        fig.savefig(O/(name+'.'+ext),dpi=360,bbox_inches='tight',pad_inches=.04)
    plt.close(fig)
def plot():
    rows=read(P/'convergence/trace.csv')
    assert len(rows)==15*121 and max(float(r['checkpoint_maxdiff']) for r in rows if r['checkpoint_maxdiff'])<1e-6
    plt.rcParams.update({'font.family':'Times New Roman','font.size':13,'axes.titlesize':14,'axes.titlepad':7,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#31404b','axes.labelcolor':'#182838','pdf.fonttype':42,'svg.fonttype':'none','legend.frameon':False,'legend.fontsize':11.5})
    blu='#145887'; red='#b14724';green='#187b69'
    steps=np.arange(0,6001,50)
    fields=['train_loss','validation_loss','train_mixed_mae','validation_mixed_mae','validation_clean_mae']
    series={k:np.array([float(r[k]) for r in rows]).reshape(5,3,121) for k in fields}
    mean={k:v.mean((0,1)) for k,v in series.items()}
    with (P/'convergence/mean.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['step',*fields,'max_mixed_error','seed_sd_mixed'])
        for i,s in enumerate(steps):
            w.writerow([s,*[mean[k][i] for k in fields],max(float(r['mixed_max']) for r in rows if int(r['step'])==s),series['validation_mixed_mae'][:,:,i].mean(0).std(ddof=1)])
    fig,axs=plt.subplots(2,2,figsize=(10.5,7),layout='constrained')
    for j,(a,tit) in enumerate(zip(axs.flat,['(a) Full loss history','(b) Loss after 500 updates','(c) Combined perturbations','(d) Held-out thickness groups'])):
        a.set_title(tit)
        a.grid(axis='y',color='#dee5e9',lw=.55)
        a.set_axisbelow(True);a.axvline(2000,ls='--',lw=1,c='#53636e')
        a.set_xlabel('Parameter updates')
        lo=500 if j in (1,3) else 0
        a.set_xlim(lo,6000);a.set_xticks([lo,2000,4000,6000]);a.set_ylabel('Smooth L1 loss' if j<2 else 'MAE (μm)')
        if j<3:
            for lab,k,col in zip(['Training','Validation'],fields[:2] if j<2 else fields[2:4],[blu,red]):
                a.plot(steps,mean[k],lw=1.6,label=lab,c=col)
            a.set_ylim([(0,.55),(.018,.082),(.012,.064)][j])
            a.legend(loc='upper right',ncol=2)
        else:
            for n,(ys,cl) in enumerate(zip(series['validation_mixed_mae'].mean(1),[blu,red,green,'#765293','#9a7108'])):
                a.plot(steps[10:],ys[10:],lw=1.25,label=str(n+1),color=cl)
            low,high=a.get_ylim();a.set_ylim(low,high+(high-low)*.28)
            a.legend(loc='upper center',ncol=5,columnspacing=.8,handlelength=1.25,handletextpad=.35)
    save(fig,'Fig4_2')
    root=P/'saw_prnet'
    data=[r for n in range(1,6) for r in read(root/f'fold{n}.csv') if r['condition']=='noise_jitter']
    hs=np.array([float(r['h_um']) for r in data])
    unique=np.unique(hs)
    met={(r['condition'],r['model']):float(r['mae']) for r in read(root/'metrics.csv')}
    fig,(a,b)=plt.subplots(1,2,figsize=(11,3.95),layout='constrained')
    a.set_title('(a) Combined perturbations');b.set_title('(b) Error by condition')
    for axis in (a,b):
        axis.grid(axis='y',color='#dee5e9',lw=.55);axis.set_axisbelow(True);axis.set_ylabel('MAE (μm)')
    for m,(name,method,color,mark) in enumerate([('Cubic calibration','cubic',blu,'o'),('SAW-PRNet','both',red,'s')]):
        keys=['cubic'] if not m else ['both_42','both_2026','both_3407']
        err=abs(np.array([[float(r[k]) for k in keys] for r in data])-hs[:,None])
        assert abs(err.mean()-met['noise_jitter',method])<1.e-8
        a.plot(unique,[err[hs==u].mean() for u in unique],lw=1.35,ms=4.6,mfc='white',marker=mark,color=color,label=name)
        conds=['nominal','noise20','shift','dilation','noise_jitter']
        b.bar(np.arange(5)+(m-.5)*.37,[met[k,method] for k in conds],width=.36,color=color,label=name)
    a.set_xlabel('Film thickness (μm)');a.set_xticks([6,6.5,7,7.5,8])
    b.set_xticks(list(range(5)),['Clean','Noise','Shift','Scaling','Mixed'],fontsize=12)
    a.set_ylim(0,.082);b.set_ylim(0,.076)
    for axis in [a,b]:axis.legend(loc='upper center',ncol=2,handlelength=1.6,columnspacing=1.1)
    save(fig,'Fig4_3')
if __name__=='__main__':plot()
