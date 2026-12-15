"""Summarize every held-out condition; export editable figures and source tables."""
from pathlib import Path
import argparse,csv,json,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont,FontProperties
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).parent))
from train import csv_write,eval_weights

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,default=ROOT/'outputs/small_sample_heads')
    args=ap.parse_args();out=args.output.resolve()
    run=json.loads((out/'run.json').read_text(encoding='utf-8'))
    if run['status']!='completed': raise RuntimeError('Run is incomplete')
    rows=read(out/'predictions.csv')
    conditions=list(dict.fromkeys(r['condition'] for r in rows))
    seeds=run['seeds'];metrics=[];by_seed=[]
    for cond in conditions:
        for model in ['cubic','original','ridge','bayesian']:
            seedvals=[]
            for seed in seeds:
                rs=[r for r in rows if r['condition']==cond and int(r['seed'])==seed]
                h=np.array([float(r['h_um']) for r in rs])
                w=eval_weights(h,np.array([cond]*len(h)))
                e=np.array([float(r[model])-float(r['h_um']) for r in rs])
                coverage=np.array([float(r['lower95_um'])<=float(r['h_um'])<=float(r['upper95_um']) for r in rs])
                widths=np.array([float(r['upper95_um'])-float(r['lower95_um']) for r in rs])
                item=dict(condition=cond,model=model,seed=seed,n_thickness=len(np.unique(h)),n_rows=len(rs),
                    mae_um=float(w@abs(e)),rmse_um=float(np.sqrt(w@(e*e))),max_abs_error_um=float(abs(e).max()),
                    coverage95=float(w@coverage) if model=='bayesian' else '',
                    width95_um=float(w@widths) if model=='bayesian' else '')
                by_seed.append(item);seedvals.append(item)
            metrics.append(dict(condition=cond,model=model,n_thickness=seedvals[0]['n_thickness'],
                mae_um=np.mean([s['mae_um'] for s in seedvals]),
                seed_sd_um=np.std([s['mae_um'] for s in seedvals],ddof=1) if len(seeds)>1 else 0,
                rmse_um=np.mean([s['rmse_um'] for s in seedvals]),max_abs_error_um=max(s['max_abs_error_um'] for s in seedvals),
                coverage95=np.mean([s['coverage95'] for s in seedvals]) if model=='bayesian' else '',
                width95_um=np.mean([s['width95_um'] for s in seedvals]) if model=='bayesian' else ''))
    csv_write(out/'metrics.csv',metrics);csv_write(out/'metrics_by_seed.csv',by_seed)
    figdir=out/'figures';figdir.mkdir(exist_ok=True)
    font=findfont(FontProperties(family='Times New Roman'),fallback_to_default=False)
    plt.rcParams.update({'font.family':'Times New Roman','font.size':11,'axes.titlesize':12,'axes.linewidth':.8,
                         'legend.frameon':False,'svg.fonttype':'none','pdf.fonttype':42,'savefig.dpi':300})
    def save(fig,name):
        for ext in ['png','pdf','svg']: fig.savefig(figdir/(name+'.'+ext),bbox_inches='tight',facecolor='white')
        plt.close(fig)
    curves=[read(p) for p in sorted(out.glob('fold*_seed*/inner_training.csv'))]
    tr=np.array([[float(r['train_loss']) for r in q] for q in curves])
    va=np.array([[float(r['validation_loss']) for r in q] for q in curves])
    tm=np.array([[float(r['train_mae_um']) for r in q] for q in curves])
    vm=np.array([[float(r['validation_mae_um']) for r in q] for q in curves])
    epochs=np.arange(1,run['epochs']+1)
    fig,axs=plt.subplots(1,2,figsize=(9,3.3),layout='constrained')
    for ax,a,b,title,ylabel in zip(axs,[tr,tm],[va,vm],['(a) Loss','(b) Thickness error'],['Smooth L1 loss','MAE (μm)']):
        for line in b: ax.plot(epochs,line,color='#c65b42',alpha=.12,lw=.6)
        ax.plot(epochs,a.mean(0),color='#165b8c',label='Training',lw=1.7)
        ax.plot(epochs,b.mean(0),color='#b44733',label='Validation',lw=1.7)
        ax.set(xlabel='Epoch',ylabel=ylabel,title=title);ax.legend()
        ax.tick_params(direction='in',top=True,right=True)
    save(fig,'training')
    csv_write(out/'curve_means.csv',[dict(epoch=int(e),train_loss=float(tr[:,j].mean()),validation_loss=float(va[:,j].mean()),
               train_mae_um=float(tm[:,j].mean()),validation_mae_um=float(vm[:,j].mean())) for j,e in enumerate(epochs)])
    colors=['#888888','#165b8c','#259080']
    fig,axs=plt.subplots(1,2,figsize=(8.3,3.3),layout='constrained')
    for ax,cond,title in zip(axs,['nominal','noise_jitter'],['(a) Nominal','(b) Mixed perturbations']):
        subset=[next(r for r in metrics if r['condition']==cond and r['model']==model) for model in ['cubic','original','ridge']]
        ax.bar(np.arange(3),[r['mae_um'] for r in subset],color=colors,width=.6,
               yerr=[r['seed_sd_um'] for r in subset],capsize=3)
        ax.set_xticks(range(3),['Cubic','Linear head','Ridge / Bayes'])
        ax.set(ylabel='MAE (μm)',title=title,ylim=(0,None))
        ax.tick_params(direction='in',top=True,right=True)
    save(fig,'head_comparison')
    bs=[r for r in metrics if r['model']=='bayesian']
    labels={'nominal':'Nominal','shift':'Shift','dilation':'Dilation','noise_jitter':'Mixed','jitter_only':'Jitter',
            'noise_only':'Noise','spot3':'Spot 3','spot10':'Spot 10','late2':'Late 2','noise20':'Noise 20'}
    fig,axs=plt.subplots(2,1,figsize=(8.8,5.5),layout='constrained',sharex=True)
    pos=np.arange(len(bs))
    axs[0].bar(pos,[r['coverage95']*100 for r in bs],color='#165b8c',width=.6)
    axs[0].axhline(95,color='#b44733',ls='--',lw=1,label='Nominal 95%')
    axs[0].set(ylabel='Coverage (%)',ylim=(0,105),title='(a) Interval coverage');axs[0].legend(loc='lower right')
    axs[1].bar(pos,[r['width95_um'] for r in bs],color='#259080',width=.6)
    axs[1].set(ylabel='Interval width (μm)',title='(b) Interval width')
    axs[1].set_xticks(pos,[labels.get(r['condition'],r['condition']) for r in bs],rotation=30,ha='right')
    for ax in axs: ax.tick_params(direction='in',top=True,right=True)
    save(fig,'interval_check')
    report=dict(font=font,curves=len(curves),epochs=run['epochs'],
                first_train_loss=float(tr[:,0].mean()),last_train_loss=float(tr[:,-1].mean()),
                first_validation_loss=float(va[:,0].mean()),last_validation_loss=float(va[:,-1].mean()),
                last20_train_loss=float(tr[:,-min(20,run['epochs']):].mean()),
                last20_validation_loss=float(va[:,-min(20,run['epochs']):].mean()),
                caveats=['Figures show encoder training, Gaussian head is solved analytically.',
                         'Fold results share training data; seed SD is not a confidence interval for population accuracy.',
                         'Coverage is conditional and tested on correlated augmentations, not on experimental thickness labels.'])
    (out/'evaluation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False),flush=True)
    for r in metrics:
        if r['condition'] in ('nominal','noise_jitter'): print(r)

if __name__=='__main__': main()

