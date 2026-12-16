"""Matched perturbation controls and exploratory mixed augmentation. Never train on scan values."""
from train_fig46 import fit,O,I,HERE,DEVICE,SEEDS,STEPS,torch,read,save,np,Polynomial,make_catalog_regressor
from prepare import encode,CubicSpline
D=HERE/'mixed'
D.mkdir(exist_ok=True)
names=['tsla_attachment','os_attachment','wavelet_attachment']
def generate():
    cache=np.load(I/'cache.npz')
    r=read(I/'design.csv');x0=np.load(I/'waves.npz')['x']
    h=np.array([float(d['h_um']) for d in r])
    cond=np.array([d['condition'] for d in r])
    f=np.array([int(d['fold']) for d in r])
    pk=np.array([float(d['peak_MHz']) for d in r])
    df=np.array([float(d['delta_gmm_MHz']) for d in r])
    rng=np.random.default_rng(801);trng=np.random.default_rng(19137)
    t=np.arange(1501)*.1;tn=t[:1201]
    record=[];waves=[]
    for j,th in enumerate(cache['hs']):
        w=cache['wave'][j]
        cs=CubicSpline(t,w-w[:1201].mean(),extrapolate=False)
        def scale(idx,jit):
            grid=(tn[None,:]-jit[:,None])*(1+df[idx,None]/cache['peak'][j])
            u=cs(np.maximum(grid,0))
            u[grid<0]=-w[:1201].mean()
            return u
        def add(idx,mode,v):
            z,peak=encode(v)
            if mode=='noise_jitter':
                assert np.max(abs(peak-pk[idx]))<1e-7 and np.max(abs(z-x0[idx]))<1e-6
                return
            waves.append(z)
            for ii,k in enumerate(idx):
                record.append((h[k],f[k],mode,peak[ii]))
        for train in (True,False):
            idx=np.flatnonzero((h==th)&(cond==('train_shift' if train else 'noise_jitter')))
            n=len(idx);gen=trng if train else rng
            jitter=gen.uniform(-2,2,n)
            u=scale(idx,jitter);v=scale(idx,np.zeros(n))
            rand=gen.normal(size=u.shape)*.1
            if train:
                add(idx,'train_scale',v)
                add(idx,'train_mix',u+rand*np.std(u,axis=1,keepdims=True))
            else:
                add(idx,'jitter_only',u)
                add(idx,'noise_only',v+rand*np.std(v,axis=1,keepdims=True))
                add(idx,'noise_jitter',u+rand*np.std(u,axis=1,keepdims=True))
    ih,iff,ic,ip=map(np.array,zip(*record))
    return (np.r_[h,ih],np.r_[f,iff],np.r_[cond,ic],np.r_[pk,ip],torch.as_tensor(np.vstack([x0,*waves])[:,None,:],device=DEVICE))
def main():
    h,f,c,pk,x=generate()
    print('Paired inputs verified',x.shape)
    for fold in (1,2,3,4,5,0):
        nom=np.flatnonzero((f!=fold)&(c=='nominal'))
        tr=np.isin(c,['train_shift','train_scale','train_mix'])
        ids=np.array([[i]+list(np.flatnonzero((h==h[i])&tr)) for i in nom])
        assert ids.shape==(16 if fold else 20,97) and np.all(f[ids]!=fold)
        poly=Polynomial.fit(pk[nom],h[nom],3)
        target=h-poly(pk)
        if fold:
            hold=np.flatnonzero((f==fold)&~tr)
            assert not set(h[hold])&set(h[ids].flatten())
            rec=np.load(I/'receiver.npz');cache=np.load(I/'cache.npz')
            val=np.flatnonzero(cache['foldid']==fold)
            xx=[x[hold]];rows=[dict(fold=fold,h_um=h[i],condition=c[i],cubic=poly(pk[i])) for i in hold]
            for mode in ['spot3','spot10','late2','noise20']:
                xx.append(torch.as_tensor(rec[mode+'_x'][val,None,:],device=DEVICE))
                for j in val:rows.append(dict(fold=fold,h_um=cache['hs'][j],condition=mode,cubic=poly(rec[mode+'_f'][j])))
            ev=torch.cat(xx)
        else:
            cache=np.load(I/'cache.npz');ev=torch.as_tensor(cache['meas_x'][:,None,:],device=DEVICE)
            rows=[dict(scan=r['scan'],site_id=r['site_id'],cubic=poly(float(r['peak_MHz']))) for r in read(I/'sites.csv')]
        base=np.array([t['cubic'] for t in rows])
        dest=D/f'fold{fold}.csv'
        if dest.exists():continue
        folder=D/f'cv{fold}';folder.mkdir(exist_ok=True)
        for typ in names:
            for seed in SEEDS:
                label=f'{typ}_aug_{seed}'
                prior=torch.load((O/f'cv{fold}' if fold else O)/(label+'.pt'),map_location='cpu',weights_only=False)
                net=make_catalog_regressor(typ)
                net.load_state_dict(prior['state']);net.to(DEVICE).eval()
                with torch.inference_mode():
                    y0=torch.cat([net(q) for q in ev.split(64)]).cpu().numpy().astype(float)*prior['scale']+prior['mu']
                y1,model,mu,sc,loss=fit(typ,x,target,ids,seed,ev,STEPS)
                assert y1.shape==base.shape and np.isfinite(y1).all()
                for row,v0,v1 in zip(rows,base+y0,base+y1):
                    row[label]=v0;row[label.replace('_aug_','_mix_')]=v1
                torch.save(dict(state=model.cpu().state_dict(),mu=mu,scale=sc,seed=seed,model=typ,
                    calibration=poly.convert().coef.tolist(),steps=STEPS,training='mixed'),folder/(label.replace('_aug_','_mix_')+'.pt'))
        save(dest,rows)
        print(dest,flush=True)
if __name__=='__main__':main()
