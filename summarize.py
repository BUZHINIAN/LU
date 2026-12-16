"""Summary of per-seed out-of-fold errors and unlabeled scan outputs."""
import numpy as np
from prepare import HERE,I,read,save
O=HERE/'verified'
METHODS=['cubic','direct_nom','direct_aug','residual_nom','residual_aug']
CONDS=['nominal','shift','dilation','noise_jitter']
def preds(rs,m):
    return np.array([[float(r[m])] if m in ['cubic','conditional_011_um'] else [float(r[f'{m}_{s}']) for s in [42,2026,3407]] for r in rs])
def summarize():
    rr=sum([read(O/f'fold{i}.csv') for i in range(1,6)],[])
    exp=read(O/'fold0.csv')
    assert len(rr)==980 and len(exp)==498
    summary=[];per_h=[]
    for cond in CONDS:
        sub=[r for r in rr if r['condition']==cond]
        h=np.array([float(r['h_um']) for r in sub])
        assert len(np.unique(h))==20
        for method in METHODS:
            p=preds(sub,method);e=p-h[:,None]
            abs_e=abs(e);a=abs_e.mean(axis=0)
            inner=abs_e[(h>6)&(h<8)]
            summary.append(dict(condition=cond,method=method,n_thickness=20,n_examples=len(h),seeds=e.shape[1],
                MAE_um=a.mean(),seed_sd_MAE_um=a.std(ddof=1) if len(a)>1 else 0.,RMSE_um=np.sqrt(np.mean(e*e)),
                max_abs_um=abs_e.max(),inner_MAE_um=inner.mean(),out_of_range_rate=np.mean((p<6)|(p>8))))
            print(cond,method,*(f'{q:.6f}' for q in [a.mean(),abs_e.max(),inner.mean()]))
            for hi in np.unique(h):
                sel=h==hi
                per_h.append(dict(condition=cond,method=method,h_um=hi,MAE_um=abs_e[sel].mean(),signed_bias_um=e[sel].mean()))
    save(O/'validation.csv',summary);save(O/'per_thickness.csv',per_h)
    summary=[]
    for scan in sorted(set(r['scan'] for r in exp)):
        sub=[r for r in exp if r['scan']==scan]
        for method in ['conditional_011_um']+METHODS:
            sub2=[r for r in sub if method!='conditional_011_um' or r[method].lower() not in ['','nan']]
            p=preds(sub2,method);m=p.mean(axis=1)
            sd=p.std(axis=1,ddof=1) if p.shape[1]>1 else np.zeros(len(m))
            q1,md,q3=np.quantile(m,[.25,.5,.75],method='hazen')
            out=np.sum((m<6)|(m>8))
            correction=np.median(abs(m-preds(sub2,'cubic')[:,0]))
            summary.append(dict(scan=scan,method=method,n=len(m),median_um=md,Q1_um=q1,Q3_um=q3,
                  outside=out,median_seed_sd_um=np.median(sd),median_abs_difference_from_cubic_um=correction))
            if '1109' in scan: print(scan,method,len(m),out,*(f'{q:.6f}' for q in [md,q1,q3,np.median(sd),correction]))
    save(O/'measured.csv',summary)
    print('Total network fits',sum(len(read(O/f'trainlog{i}.csv')) for i in range(6)))
if __name__=='__main__':summarize()
