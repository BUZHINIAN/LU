"""Independent frequency-only comparison. All peaks here are model outputs, not experiments.
The 20-um second period is a prospective theoretical design only."""
import numpy as np
from scipy.interpolate import CubicSpline
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures,StandardScaler
from sklearn.pipeline import make_pipeline
from prepare import I,HERE,read,save
from gmm import forward,E0,NU0,RHO0
O=HERE/'verified';O.mkdir(exist_ok=True)
def fit_gmm_nominal(freq,curve):
    # Solve least squares for BOTH or ONE nominal peak(s), bounded to the same interval for all methods.
    h=np.full(len(freq),7.)
    for _ in range(7):
        s=curve(h,1)
        h=np.clip(h+np.sum((freq-curve(h))*s,axis=1)/np.sum(s*s,axis=1),6.,8.)
    return h
def main():
    rows=[r for r in read(I/'design.csv') if r['condition'] in ['nominal','train_shift','shift']]
    h=np.array([float(r['h_um']) for r in rows]);f=np.array([int(r['fold']) for r in rows])
    aug=np.array([r['condition']=='train_shift' for r in rows])
    test=np.array([r['condition']=='shift' for r in rows])
    nom=~(aug|test)
    p=np.array([[float(r[t]) for t in ['E_GPa','nu','rho_kg_m3']] for r in rows])/[E0/1e9,NU0,RHO0]-1
    freq=np.c_[np.array([float(r['f_gmm_MHz']) for r in rows]),forward(h,p,20.)]
    grid=np.linspace(6,8,201)
    fs=np.stack([forward(grid,[0.,0.,0.],period) for period in [22.77,20.]],axis=1)
    assert np.all(np.diff(fs,axis=0)<0)
    noise=np.random.default_rng(3391).normal(size=freq.shape)
    out=[]
    # Matched single- and dual-frequency inversion, same observed inputs and 6..8 um support.
    for dim in [1,2]:
        curve=CubicSpline(grid,fs[:,:dim])
        for std in [0.,.1]:
            x=(freq+std*noise)[:,:dim]
            for fold in range(1,6):
                train=aug&(f!=fold)
                train0=nom&(f!=fold)
                va=test&(f==fold)
                assert train.sum()==512 and va.sum()==64 and not (set(h[train])&set(h[va]))
                def learn(mask):
                    # Fixed hyperparameters and degree. A nuisance-aware supervised polynomial predictor.
                    model=make_pipeline(StandardScaler(),PolynomialFeatures(3,include_bias=False),Ridge(alpha=.001))
                    return np.clip(model.fit(x[mask],h[mask]).predict(x[va]),6,8)
                ml=learn(train)
                plain=learn(train0)
                base=fit_gmm_nominal(x[va],curve)
                # Physics baseline with material covariance estimated from training draws only.
                # A single global covariance, not trained on the evaluated thickness.
                delta=x[train]-curve(h[train])
                cov=np.atleast_2d(np.cov(delta.T))
                W=np.linalg.inv(cov+np.eye(dim)*1.e-8)
                weighted=base.copy()
                for _ in range(7):
                    s=curve(weighted,1)
                    v=s@W
                    weighted=np.clip(weighted+np.sum(v*(x[va]-curve(weighted)),axis=1)/np.sum(v*s,axis=1),6,8)
                for j,k in enumerate(np.flatnonzero(va)):
                    out.append(dict(n_peaks=dim,noise_sd_MHz=std,fold=fold,h_um=h[k],material_id=rows[k]['material_id'],
                        f22p77_MHz=x[k,0],f20_MHz=x[k,1] if dim==2 else '',GMM=base[j],
                        GMM_weighted=weighted[j],ridge_nom=plain[j],ridge_aug=ml[j]))
    save(O/'physics_predictions.csv',out)
    summary=[]
    for d in [1,2]:
        for st in [0,.1]:
            for group in ['all','inner']:
                sub=[r for r in out if r['n_peaks']==d and r['noise_sd_MHz']==st and (group=='all' or 6<r['h_um']<8)]
                for model in ['GMM','GMM_weighted','ridge_nom','ridge_aug']:
                    e=np.array([r[model]-r['h_um'] for r in sub])
                    summary.append(dict(n_peaks=d,noise_sd_MHz=st,group=group,method=model,n=len(sub),
                        MAE_um=np.mean(abs(e)),RMSE_um=np.sqrt(np.mean(e**2)),max_abs_um=max(abs(e))))
                    if group=='all':print(d,st,model,round(np.mean(abs(e)),6))
    save(O/'physics_summary.csv',summary)
if __name__=='__main__':main()
