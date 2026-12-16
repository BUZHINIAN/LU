"""Paired scores over the 20 development thicknesses. No measured ground truth."""
from prepare import I,HERE,read,save
import numpy as np
O=HERE/'figure46'
MODELS=['tsla_attachment','os_attachment','wavelet_attachment']
KEYS=['cubic']+[m+'_'+kind for m in MODELS for kind in ('nom','aug')]
CONDITIONS=['nominal','shift','dilation','noise_jitter','spot3','spot10','late2','noise20']
def est(sub,m):
    return np.array([[float(z[m])] if m in ('cubic','conditional_011_um') else [float(z[m+'_'+str(s)]) for s in [42,2026,3407]] for z in sub])
def main():
    rr=[];logs=[]
    for f in [1,2,3,4,5,0]:
        logs.extend(read(O/f'trainlog{f}.csv'))
        new=read(O/f'fold{f}.csv')
        assert len(new)==(196 if f else 498)
        if f:
            new+=read(O/f'receiver_fold{f}.csv')
            assert all(int(z['fold'])==f for z in new)
            assert len(set(z['h_um'] for z in new))==4
            rr+=new
        else:measured=new
    assert len(logs)==108 and all(int(z['steps'])==2000 for z in logs)
    assert len(rr)==1060
    S=[];byh=[];byseed=[]
    for c in CONDITIONS:
        sub=[r for r in rr if r['condition']==c]
        h=np.array([float(r['h_um']) for r in sub]);hs=np.unique(h)
        assert len(hs)==20
        ref=abs(est(sub,'cubic')[:,0]-h)
        for m in KEYS:
            p=est(sub,m);e=p-h[:,None];ae=abs(e)
            assert np.isfinite(e).all()
            mae=ae.mean(axis=0)
            wins=0
            for hv in hs:
                t=h==hv
                wins+=int(ae[t].mean()<ref[t].mean())
                byh.append(dict(condition=c,model=m,h_um=hv,MAE_um=ae[t].mean(),signed_bias_um=e[t].mean(),max_abs_um=ae[t].max()))
            for n,avg in enumerate(mae):
                byseed.append(dict(condition=c,model=m,seed=[42,2026,3407][n] if m!='cubic' else '',MAE_um=avg,max_abs_um=ae[:,n].max()))
            S.append(dict(condition=c,model=m,n=len(h),n_thickness=20,n_seed=len(mae),MAE_um=mae.mean(),sd_MAE_um=mae.std(ddof=1) if len(mae)>1 else 0,
                         max_abs_um=ae.max(),RMSE_um=np.sqrt(np.mean(e*e)),better_than_cubic=wins,worst_h_um=h[np.unravel_index(ae.argmax(),ae.shape)[0]]))
        print(c,*(f"{r['MAE_um']:.6f}" for r in S[-7:]))
    save(O/'scores.csv',S);save(O/'by_thickness.csv',byh);save(O/'by_seed.csv',byseed)
    summary=[];points=[]
    for scan in sorted(set(z['scan'] for z in measured)):
        sub=[z for z in measured if z['scan']==scan]
        out=[{k:r[k] for k in ['scan','site_id','x_nominal_mm','peak_MHz','conditional_011_um','cubic']} for r in sub]
        for m in ['conditional_011_um']+KEYS:
            pp=est(sub,m);ok=np.isfinite(pp).all(axis=1)
            if m!='conditional_011_um':assert ok.all()
            p=pp.mean(axis=1);sd=pp.std(axis=1,ddof=1) if pp.shape[1]>1 else np.zeros(len(sub))
            if pp.shape[1]>1:
                for row,q,s in zip(out,p,sd):row[m+'_um']=q;row[m+'_seed_sd']=s
            q1,med,q3=np.quantile(p[ok],[.25,.5,.75],method='hazen')
            outside=int(np.sum((p[ok]<6)|(p[ok]>8)))
            diff=np.median(abs(p[ok]-est(sub,'cubic')[ok,0]))
            summary.append(dict(scan=scan,model=m,n=ok.sum(),median_um=med,Q1_um=q1,Q3_um=q3,outside=outside,
                     median_sd_um=np.median(sd[ok]),abs_correction_median_um=diff))
            if '1109/' in scan:print(m,f'{med:.6f} {q1:.5f} {q3:.5f} {outside} {np.median(sd):.5f}')
        points+=out
    save(O/'scan_summary.csv',summary);save(O/'site_estimates.csv',points)
if __name__=='__main__':main()
