"""SAW-PRNet. Reproducible peak-referenced thickness correction for 120 ns A-scans."""
from pathlib import Path
import argparse,csv,math,time
import numpy as np
import torch
from torch import nn
from scipy.signal import hilbert,windows,resample_poly
from scipy.io import loadmat
from numpy.polynomial import Polynomial
from prepare import read,save,HERE,I
O=HERE/'saw_prnet'
O.mkdir(exist_ok=True)
SEEDS=(42,2026,3407)
MODES=('both','spectrum','envelope','global')
STEPS=2000
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

def descriptors(x,peak):
    """Peak-relative normalized spectral shape, and normalized envelope autocorrelation."""
    x=np.asarray(x,dtype=float).reshape(-1,512)
    assert len(x)==len(peak) and np.isfinite(x).all()
    window=windows.tukey(512,.2)
    time_ns=np.arange(512)*(120/512)
    kernel=np.exp(-2j*np.pi*.001*np.outer(time_ns,np.arange(-40,41)))
    z=x*window*np.exp(-2j*np.pi*.001*np.outer(peak,time_ns))
    spectrum=abs(z@kernel)
    spectrum/=spectrum[:,40:41].copy().clip(1e-12)
    env=abs(hilbert(x,axis=-1))
    corr=np.fft.irfft(abs(np.fft.rfft(env,n=1024))**2,n=1024)
    ac=corr[:,4:257:4]/corr[:,0:1].clip(1e-12)
    return np.column_stack([spectrum,ac])

def difference(feat,peak,p_ref,z_ref,global_ref=False):
    if global_ref:return feat-z_ref.mean(axis=0)
    assert np.all(np.diff(p_ref)>0)
    hi=np.clip(np.searchsorted(p_ref,peak),1,len(p_ref)-1);lo=hi-1
    # Linear continuation with nearest two nodes for held-out endpoints. Flag it.
    a=((peak-p_ref[lo])/(p_ref[hi]-p_ref[lo]))[:,None]
    return feat-(z_ref[lo]+a*(z_ref[hi]-z_ref[lo]))

class SAWPRNet(nn.Module):
    """Bias-free correction: a matched pair maps exactly to zero."""
    def __init__(self,mode='both'):
        super().__init__();self.mode=mode
        self.shape=nn.Linear(81,12,bias=False)
        self.envelope=nn.Linear(64,12,bias=False)
        self.fusion=nn.Sequential(nn.Linear(24,8,bias=False),nn.Tanh(),nn.Linear(8,1,bias=False))
    def forward(self,d):
        a=torch.tanh(self.shape(d[:,:81]))
        b=torch.tanh(self.envelope(d[:,81:]))
        if self.mode=='spectrum':b=b*0
        if self.mode=='envelope':a=a*0
        return self.fusion(torch.cat((a,b),dim=1)).squeeze(-1)

def fit(train,labels,ids,mode,seed,scale):
    torch.manual_seed(seed)
    net=SAWPRNet(mode)
    opt=torch.optim.AdamW(net.parameters(),lr=1e-5,weight_decay=.0001,foreach=False)
    rng=np.random.default_rng(seed)
    choices=rng.integers(1,ids.shape[1],size=(STEPS,len(ids)))
    choices[rng.random(choices.shape)<.25]=0
    batches=torch.from_numpy(ids[np.arange(len(ids)),choices])
    truth=torch.tensor(labels/scale,dtype=torch.float32)
    net.train()
    for k,idx in enumerate(batches,1):
        opt.param_groups[0]['lr']=.001*(k/100 if k<=100 else .1+.45*(1+math.cos(math.pi*(k-100)/1900)))
        opt.zero_grad(set_to_none=True)
        loss=nn.functional.smooth_l1_loss(net(train[idx]),truth[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
    net.eval()
    assert torch.isfinite(loss) and net(torch.zeros(1,145)).item()==0
    return net

def features(z,p,ref,mode):
    return difference(z,p,ref['pk'],ref['feat'],mode=='global')/ref['scale']
def infer(net,x,scale):
    with torch.no_grad():return net(torch.as_tensor(x,dtype=torch.float32)).numpy().astype(float)*scale

def experiment():
    from mixed_check import generate
    h,f,c,pk,x=generate();x=x.cpu().numpy().reshape(-1,512)
    feats=descriptors(x,pk)
    cache=np.load(I/'cache.npz');recv=np.load(I/'receiver.npz')
    begin=time.time()
    for fold in [1,2,3,4,5,0]:
        nom=np.flatnonzero((f!=fold)&(c=='nominal'))
        nom=nom[np.argsort(pk[nom])]
        tr=np.isin(c,['train_shift','train_scale','train_mix'])
        # Retain the same batch ordering as the earlier mixed-training runs.
        ids=np.array([[i]+list(np.flatnonzero((h==h[i])&tr)) for i in sorted(nom)])
        assert ids.shape==(16 if fold else 20,97) and np.all(f[ids]!=fold)
        poly=Polynomial.fit(pk[nom],h[nom],3)
        target=h-poly(pk)
        rms=float(np.sqrt(.25*np.mean(target[ids[:,0]]**2)+.75*np.mean(target[ids[:,1:]]**2)))
        rows=read(HERE/'mixed'/f'fold{fold}.csv')
        if fold:
            hold=np.flatnonzero((f==fold)&~tr)
            assert not set(h[hold])&set(h[ids].flatten())
            val=np.flatnonzero(cache['foldid']==fold)
            modes=['spot3','spot10','late2','noise20']
            p=np.concatenate([pk[hold]]+[recv[m+'_f'][val] for m in modes])
            xx=np.vstack([x[hold]]+[recv[m+'_x'][val] for m in modes])
            assert np.allclose([float(r['h_um']) for r in rows],np.r_[h[hold],np.tile(cache['hs'][val],4)])
        else:p=cache['meas_f'];xx=cache['meas_x']
        z=descriptors(xx,p)
        assert np.allclose(poly(p),[float(r['cubic']) for r in rows],atol=1.e-7,rtol=0)
        rows=[{k:r[k] for k in r if k in ('h_um','condition','scan','site_id','cubic','fold') or k.startswith('os_attachment_mix_')} for r in rows]
        for r,v in zip(rows,p):
            r['peak_MHz']=v;r['peak_outside_nodes']=int(v<pk[nom].min() or v>pk[nom].max())
        sub=O/f'cv{fold}';sub.mkdir(exist_ok=True)
        for mode in MODES if fold else ['both']:
            ref=dict(pk=pk[nom],feat=feats[nom],poly=poly.convert().coef,output_scale=rms)
            dif=difference(feats,pk,ref['pk'],ref['feat'],mode=='global')
            vals=dif[ids.ravel()]
            ref['scale']=np.repeat([np.sqrt(np.mean(u*u)) for u in (vals[:,:81],vals[:,81:])],[81,64])
            train=torch.tensor(dif/ref['scale'],dtype=torch.float32)
            test=features(z,p,ref,mode)
            ref['maxnorm']=np.linalg.norm(train[ids.ravel()].numpy(),axis=1).max()
            if mode=='both':
                for r,ratio in zip(rows,np.linalg.norm(test,axis=1)/ref['maxnorm']):r['norm_ratio']=ratio
            np.savez(sub/f'{mode}.npz',**ref)
            for seed in SEEDS:
                path=sub/f'{mode}_{seed}.pt'
                if not path.exists():
                    net=fit(train,target,ids,mode,seed,rms)
                    torch.save(net.state_dict(),path)
                loaded=SAWPRNet(mode)
                loaded.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));loaded.eval()
                estimate=poly(p)+infer(loaded,test,rms)
                assert np.isfinite(estimate).all()
                for r,y in zip(rows,estimate):r[f'{mode}_{seed}']=y
        save(O/f'fold{fold}.csv',rows)
        print('fold',fold,'elapsed',round(time.time()-begin,2),flush=True)
    summarize()

def summarize():
    rows=[r for fold in range(1,6) for r in read(O/f'fold{fold}.csv')]
    s=[]
    for cond in dict.fromkeys(r['condition'] for r in rows):
        subset=[r for r in rows if r['condition']==cond]
        truth=np.array([float(r['h_um']) for r in subset])
        assert len(np.unique(truth))==20
        base=np.abs(np.array([float(r['cubic']) for r in subset])-truth)
        for mode in ['cubic','os_attachment_mix',*MODES]:
            err=np.abs(np.array([[float(r[f'{mode}_{seed}']) for seed in SEEDS] for r in subset])-truth[:,None]) if mode!='cubic' else base[:,None]
            win=sum(int(err[truth==v].mean()<base[truth==v].mean()) for v in np.unique(truth))
            s.append(dict(condition=cond,model=mode,n=len(subset),mae=err.mean(),max_error=err.max(),sd=err.mean(0).std(ddof=1) if mode!='cubic' else 0,wins=win,extrapolated=sum(int(r['peak_outside_nodes']) for r in subset),outside_norm=sum(float(r['norm_ratio'])>1 for r in subset)))
        print(cond,[round(float(t['mae']),6) for t in s[-6:]])
    save(O/'metrics.csv',s)
    measured=read(O/'fold0.csv')
    t=[]
    for scan in dict.fromkeys(r['scan'] for r in measured):
        group=[r for r in measured if r['scan']==scan];preds=np.array([[float(r['both_'+str(j)]) for j in SEEDS] for r in group])
        est=preds.mean(1);ratios=np.array([float(r['norm_ratio']) for r in group])
        t.append(dict(scan=scan,n=len(group),median=np.median(est),abs_median_error=abs(np.median(est)-7),mae=np.mean(abs(est-7)),max_error=np.max(abs(est-7)),sd=np.median(preds.std(1,ddof=1)),outside_norm=sum(ratios>1),median_norm_ratio=np.median(ratios),outside_h=sum((est>8)|(est<6))))
        if scan=='20261109/take03':print(t[-1])
    save(O/'scans.csv',t)
if __name__=='__main__':
    experiment()
