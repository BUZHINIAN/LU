"""Quantify thickness deviations against the nominal value and audit paired grouped controls."""
from pathlib import Path
import csv
import numpy as np
from prepare import HERE as P,read,save
O=P/'audit';O.mkdir(exist_ok=True)
M=P/'mixed';V=P/'figure46';D=P/'duration'
scan='20261109/take03'
models=['tsla_attachment','os_attachment','wavelet_attachment']
seeds=[42,2026,3407]
def col(rows,k):return np.array([float(r[k]) for r in rows])
def preds(rows,key):
    if key=='cubic':return col(rows,key)[:,None]
    return np.column_stack([col(rows,f'{key}_{s}') for s in seeds])
def duration():
    allrows=[r for f in D.glob('cv*.csv') for r in read(f)]
    assert len(allrows)==7200
    stats=[]
    from collections import defaultdict
    groups=defaultdict(list)
    for r in allrows:groups[(r['model'],int(r['step']),r['condition'])].append(r)
    for (model,step,cond),rs in sorted(groups.items()):
        assert len(rs)==60 and len(set((r['seed'],r['h_um']) for r in rs))==60
        ma=col(rs,'mae_um')
        stats.append(dict(model=model,step=step,condition=cond,train=col(rs,'train_mae_um').mean(),mae=ma.mean(),sd=np.std([ma[col(rs,'seed')==s].mean() for s in seeds],ddof=1),worst=max(col(rs,'max_um'))))
    save(O/'duration.csv',stats)
    for r in stats:
        if r['step'] in (2000,6000) and r['condition']=='noise_jitter':
            print('step',r['model'],r['step'],*[round(r[k],6) for k in ['train','mae','worst']])
def compare():
    data=[r for f in range(1,6) for r in read(M/f'fold{f}.csv')]
    stats=[];ref=read(V/'scores.csv')
    for cond in dict.fromkeys(r['condition'] for r in data):
        rows=[r for r in data if r['condition']==cond];h=col(rows,'h_um')
        assert len(np.unique(h))==20
        baseline=abs(col(rows,'cubic')-h)
        line=[]
        for key in ['cubic']+[m+'_'+mode for mode in ['aug','mix'] for m in models]:
            err=abs(preds(rows,key)-h[:,None])
            wins=sum(int(err[h==t].mean()<baseline[h==t].mean()) for t in np.unique(h))
            results=err.mean(0)
            stats.append(dict(condition=cond,model=key,n=len(rows),mae=err.mean(),seed_sd=results.std(ddof=1) if len(results)>1 else 0,worst=err.max(),wins=wins))
            line.append(round(float(err.mean()),5))
            for r in ref:
                if (cond,key)==(r['condition'],r['model']):assert abs(float(r['MAE_um'])-err.mean())<1e-5
        print(cond,line)
    save(O/'paired.csv',stats)
    audit=[]
    for fold in range(1,6):
        nominal=[r for r in read(V/f'fold{fold}.csv') if r['condition']=='noise_jitter']
        mixed=[r for r in read(M/f'fold{fold}.csv') if r['condition']=='noise_jitter']
        assert len(nominal)==len(mixed)==64
        for r,model in zip(nominal,mixed):
            assert abs(float(r['cubic'])-float(model['cubic']))<1e-8
            ensemble=preds([model],'os_attachment_mix')[0]
            h0=float(r['h_um'])
            audit.append(dict(fold=fold,h_um=h0,material_id=r['material_id'],jitter_ns=r['jitter_ns'],delta_gmm_MHz=r['delta_gmm_MHz'],
              cubic_um=model['cubic'],pred42=ensemble[0],pred2026=ensemble[1],pred3407=ensemble[2],
              ensemble_um=ensemble.mean(),ensemble_abs_um=abs(ensemble.mean()-h0),worst_abs_um=max(abs(ensemble-h0))))
    save(O/'combined_cases.csv',sorted(audit,key=lambda r:-r['worst_abs_um']))
def nominal():
    data=read(V/'site_estimates.csv')
    drsn=read(P/'input/sites.csv')
    mix=read(M/'fold0.csv')
    dr=read(P/'verified/fold0.csv')
    assert len(data)==len(mix)==len(dr)==len(drsn)==498
    for items in zip(data,drsn,mix,dr):assert len({(r['scan'],r['site_id']) for r in items})==1
    stats=[];sites=[]
    for batch in dict.fromkeys(d['scan'] for d in data):
        u,v,w,z=[[r for r in seq if r['scan']==batch] for seq in (data,drsn,mix,dr)]
        results={k:col(u,k)[:,None] for k in ['conditional_011_um','cubic']}
        results.update({k:col(v,k)[:,None] for k in ['drsn_mean_um','residual_drsn_mean_um']})
        results.update({k:preds(z,k) for k in ['direct_nom','direct_aug','residual_nom','residual_aug']})
        for m in models:
            for mode in ['nom','aug','mix']:
                key=m+'_'+mode
                if mode=='nom':
                    results[key]=col(u,key+'_um')[:,None]
                else:
                    results[key]=preds(w,key)
                    if mode=='aug':assert np.max(abs(results[key].mean(1)-col(u,key+'_um')))<1e-5
        for key,values in results.items():
            val=values.mean(1);ok=np.isfinite(val)
            if key!='conditional_011_um':assert ok.all()
            for r,pr in zip(u,val):
                sites.append(dict(scan=batch,site_id=r['site_id'],x_mm=r['x_nominal_mm'],model=key,prediction_um=pr,signed_um=pr-7,absolute_um=abs(pr-7),absolute_pct=abs(pr-7)/.07))
            val=val[ok];ab=abs(val-7);med=np.median(val);de=abs(med-7)
            sd=np.median(values[ok].std(1,ddof=1)) if values.shape[1]>1 else (np.median(col(u,key+'_seed_sd')) if key.endswith('_attachment_nom') else '')
            stats.append(dict(scan=batch,model=key,n=len(val),median=med,bias=med-7,abs_median_error=de,relative_pct=de/.07,mae=ab.mean(),max_abs=ab.max(),rmse=np.sqrt(np.mean(ab**2)),pct_within_0p1=100*np.mean(ab<=.1),outside=sum((val<6)|(val>8)),seed_sd=sd))
            if batch==scan and key.endswith('_mix'):print(key,med,ab.mean(),sd)
    uz=[r for r in sites if r['scan']==scan and r['model']=='conditional_011_um']
    windows=np.loadtxt(P/'plotdata/实验200位置候选频峰.csv',skiprows=1,delimiter=',')
    assert np.allclose(col(uz,'x_mm'),windows[:,1])
    save(O/'window_groups.csv',[dict(quartile=i+1,n=len(ix),min_MHz=windows[ix,5].min(),max_MHz=windows[ix,5].max(),mae_um=col(uz,'absolute_um')[ix].mean()) for i,ix in enumerate(np.array_split(np.argsort(windows[:,5]),4))])
    save(O/'nominal_summary.csv',stats);save(O/'nominal_sites.csv',sites)
if __name__=='__main__':duration();compare();nominal()
