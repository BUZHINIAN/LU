"""Low-complexity control for the waveform experiment. No validation-tuned hyperparameters."""
from prepare import HERE,I,save,read
from summarize import preds,METHODS,CONDS
import numpy as np
from numpy.polynomial import Polynomial
from sklearn.kernel_ridge import KernelRidge
O=HERE/'verified'
def main():
    ds=read(I/'design.csv');cache=np.load(I/'cache.npz')
    field=lambda name,typ=float:np.array([typ(r[name]) for r in ds])
    cond=field('condition',str);fold=field('fold',int);y=field('h_um');pk=field('peak_MHz')
    arr=np.load(I/'waves.npz')['x'].astype(float)
    receiver=np.load(I/'receiver.npz')
    rr=[]
    for f in range(1,6):
        fit_nom=np.flatnonzero((fold!=f)&(cond=='nominal'))
        held=np.flatnonzero((fold==f)&(cond!='train_shift'))
        val=np.flatnonzero(cache['foldid']==f)
        test=read(O/f'fold{f}.csv');r=read(O/f'receiver_fold{f}.csv')
        x=np.concatenate([arr[held]]+[receiver[k+'_x'][val] for k in ['spot3','spot10','late2','noise20']])
        yval=np.r_[y[held],np.tile(cache['hs'][val],4)]
        joined=test+r
        assert np.allclose([float(row['h_um']) for row in joined],yval)
        poly=Polynomial.fit(pk[fit_nom],y[fit_nom],3)
        for aug in [False,True]:
            mask=(fold!=f)&((cond=='nominal')|((cond=='train_shift')&aug))
            weights=np.where(cond[mask]=='nominal',.25,.75/32.) if aug else None
            for kind in ['direct','residual']:
                ytrain=y[mask]-poly(pk[mask]) if kind=='residual' else y[mask]-y[fit_nom].mean()
                coeff=KernelRidge(alpha=1.e-5,kernel='rbf',gamma=1./(2*arr.shape[1]))
                est=coeff.fit(arr[mask],ytrain,sample_weight=weights).predict(x)
                est+=np.array([float(t['cubic']) for t in joined]) if kind=='residual' else y[fit_nom].mean()
                key='krr_'+kind+('_aug' if aug else '_nom')
                for row,a in zip(joined,est):row[key]=a
        rr.extend(joined)
    # Deployment with training parameters fixed before considering any experiment.
    measured=read(I/'sites.csv')
    nom=(cond=='nominal')
    poly=Polynomial.fit(pk[nom],y[nom],3)
    for aug in [False,True]:
        mask=nom|((cond=='train_shift')&aug)
        weight=np.where(nom[mask],.25,.75/32.) if aug else None
        reg=KernelRidge(alpha=1.e-5,kernel='rbf',gamma=1./(2*arr.shape[1]))
        reg.fit(arr[mask],y[mask]-poly(pk[mask]),sample_weight=weight)
        name='krr_residual_aug' if aug else 'krr_residual_nom'
        fitted=poly(cache['meas_f'])+reg.predict(cache['meas_x'].astype(float))
        np.savez_compressed(O/(name+'.npz'),X=reg.X_fit_,coef=reg.dual_coef_,gamma=reg.gamma,poly=poly.convert().coef)
        for row,est in zip(measured,fitted): row[name]=est
    save(O/'kernel_measured.csv',measured)
    for name in ['krr_residual_nom','krr_residual_aug']:
        ss=[r for r in measured if '1109' in r['scan']]
        v=np.array([r[name] for r in ss])
        print(name,np.quantile(v,[.25,.5,.75],method='hazen'),sum((v<6)|(v>8)),np.median(abs(v-np.array([float(t['cubic_slope_um']) for t in ss]))))
    summary=[];compare=[]
    for c in CONDS+['spot3','spot10','late2','noise20']:
        sub=[r for r in rr if r['condition']==c]
        truth=np.array([float(r['h_um']) for r in sub])
        ref=np.abs(preds(sub,'cubic')[:,0]-truth)
        for m in METHODS+['krr_direct_nom','krr_direct_aug','krr_residual_nom','krr_residual_aug']:
            p=preds(sub,m) if m in METHODS else np.array([[r[m]] for r in sub])
            error=abs(p-truth[:,None])
            hm=np.array([error[truth==h].mean() for h in np.unique(truth)])
            hm0=np.array([ref[truth==h].mean() for h in np.unique(truth)])
            summary.append(dict(condition=c,method=m,n_examples=len(sub),thicknesses=len(hm),
                        MAE_um=error.mean(),seed_sd_MAE_um=error.mean(axis=0).std(ddof=1) if p.shape[1]>1 else 0.,
                        max_abs_um=error.max(),groups_better_than_cubic=np.sum(hm<hm0)))
            if m.startswith('krr'):
                compare.extend([dict(method=m,condition=c,fold=t['fold'],h_um=t['h_um'],material_id=t.get('material_id',''),pred_um=z[0]) for t,z in zip(sub,p)])
        print(c,*(round(s['MAE_um'],6) for s in summary[-9:]))
    save(O/'combined_summary.csv',summary)
    save(O/'kernel_predictions.csv',compare)
if __name__=='__main__':main()
