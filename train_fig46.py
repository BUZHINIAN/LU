"""Figure 4.6 paired experiment. Fixed folds, material designs, initializations and optimizer budgets."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from pathlib import Path
import time,sys
import numpy as np
import torch
from catalog_blocks import make_catalog_regressor
from prepare import HERE,I,read,save
from numpy.polynomial import Polynomial
from torch.nn.functional import smooth_l1_loss
O=HERE/'figure46';O.mkdir(exist_ok=True)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic=True
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.set_num_threads(3)
torch.backends.cudnn.benchmark=False
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
STEPS=2000
SEEDS=[42,2026,3407]
def fit(typ,x,y,ids,seed,allx,steps,graph=True):
    # One row per training thickness per step. The first column holds nominal records.
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    choice=rng.integers(1,ids.shape[1],size=(steps,len(ids))) if ids.shape[1]>1 else np.zeros((steps,len(ids)),int)
    choice[rng.random(choice.shape)<.25]=0
    batches=ids[np.arange(len(ids)),choice]
    mu=float(y[ids].mean());scale=float(y[ids].std())
    if ids.shape[1]>1:
        mu=float(.25*y[ids[:,0]].mean()+.75*y[ids[:,1:]].mean())
        scale=float(np.sqrt(.25*np.mean((y[ids[:,0]]-mu)**2)+.75*np.mean((y[ids[:,1:]]-mu)**2)))
    assert scale>1e-10
    net=make_catalog_regressor(typ).to(DEVICE)
    z=torch.as_tensor((y-mu)/scale,device=DEVICE,dtype=torch.float32)
    batch=torch.as_tensor(batches,device=DEVICE,dtype=torch.long)
    idx=batch[0].clone()
    lr=torch.tensor(1.e-5,device=DEVICE)
    use_graph=graph and DEVICE=='cuda'
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=1e-4,fused=DEVICE=='cuda',capturable=use_graph)
    schedule=np.arange(1,steps+1)
    warm=min(100,steps//10)
    rates=torch.as_tensor(.001*np.where(schedule<=warm,schedule/warm,.1+.45*(1+np.cos(np.pi*(schedule-warm)/(steps-warm)))),dtype=torch.float32,device=DEVICE)
    def one_step():
        opt.zero_grad(set_to_none=True)
        loss=smooth_l1_loss(net(x.index_select(0,idx)),z.index_select(0,idx))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        return loss.detach()
    net.train()
    if use_graph:
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for k in range(8):
                idx.copy_(batch[k]);lr.copy_(rates[k]); one_step()
        torch.cuda.current_stream().wait_stream(stream)
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            loss=one_step()
    for k in range(8 if use_graph else 0,steps):
        idx.copy_(batch[k]);lr.copy_(rates[k])
        if use_graph:g.replay()
        else:loss=one_step()
    updates=int(next(iter(opt.state.values()))['step'].item())
    assert updates==steps and torch.isfinite(loss), (updates,steps,loss)
    net.eval()
    with torch.inference_mode():
        pred=torch.cat([net(q) for q in allx.split(64)]).cpu().numpy().astype(float)*scale+mu
    assert np.isfinite(pred).all()
    return pred,net,mu,scale,float(loss.item())
def main(smoke=False,eager=False):
    if '--only' in sys.argv and not smoke: raise ValueError('--only is for smoke testing')
    ds=read(I/'design.csv');cache=np.load(I/'cache.npz')
    field=lambda name,typ=float:np.array([typ(r[name]) for r in ds])
    cond=field('condition',str);fold=field('fold',int);y=field('h_um');pk=field('peak_MHz')
    arr=np.load(I/'waves.npz')['x'];x=torch.as_tensor(arr[:,None,:],device=DEVICE)
    print(DEVICE,x.shape,flush=True)
    t=time.time()
    for f in ([1] if smoke else [1,2,3,4,5,0]):
        fit_nom=np.flatnonzero((fold!=f)&(cond=='nominal'))
        assert len(fit_nom)==(16 if f else 20)
        held=np.flatnonzero((fold==f)&(cond!='train_shift'))
        assert not set(y[held])&set(y[fit_nom])
        out=O/f'fold{f}.csv'
        if not smoke and out.exists() and '--rerun' not in sys.argv:
            print('Existing results, skipping',out,flush=True);continue
        if f:
            predrows=[ds[i].copy() for i in held]; ev=x[held];freq=pk[held]
        else:
            predrows=[{k:r[k] for k in ['scan','site_id','x_nominal_mm','peak_MHz','conditional_011_um']} for r in read(I/'sites.csv')]
            ev=torch.as_tensor(cache['meas_x'][:,None,:],device=DEVICE);freq=cache['meas_f']
        extra=[]
        if f:
            recv=np.load(I/'receiver.npz')
            val=np.flatnonzero(cache['foldid']==f)
            assert len(val)==4 and not set(cache['hs'][val])&set(y[fit_nom])
            X=[];F=[]
            for name in ['spot3','spot10','late2','noise20']:
                for j in val:
                    a=recv[name+'_f'][j]
                    extra.append(dict(fold=f,h_um=cache['hs'][j],condition=name,peak_MHz=a))
                    X.append(recv[name+'_x'][j]);F.append(a)
            ev=torch.cat([ev,torch.as_tensor(np.array(X)[:,None,:],device=DEVICE)])
            freq=np.r_[freq,F]
        poly=Polynomial.fit(pk[fit_nom],y[fit_nom],3)
        base=poly(freq)
        for row,p in zip(predrows+extra,base):row['cubic']=p
        if not f:
            assert np.max(abs(base-np.array([float(r['cubic_slope_um']) for r in read(I/'sites.csv')])))<1e-5
        hist=[]
        for aug in [False,True]:
            ids=np.array([[n]+(np.flatnonzero((cond=='train_shift')&(y==y[n])).tolist() if aug else []) for n in fit_nom])
            assert np.all(fold[ids]!=f) and ids.shape[1]==(33 if aug else 1)
            for typ in ['tsla_attachment','os_attachment','wavelet_attachment']:
                if '--only' in sys.argv and typ!=sys.argv[sys.argv.index('--only')+1]:continue
                target=y-poly(pk)
                for seed in ([42] if smoke else SEEDS):
                    label=typ+('_aug' if aug else '_nom')+f'_{seed}'
                    pp,net,mu,scale,loss=fit(typ,x,target,ids,seed,ev,100 if smoke else STEPS,not eager)
                    if f==1 and seed==42 and aug:
                        again=fit(typ,x,target,ids,seed,ev,100 if smoke else STEPS,not eager)[0]
                        print('Reproducibility',label,np.max(abs(pp-again)),flush=True)
                        assert np.max(abs(pp-again))<1e-6
                    pp+=base
                    for row,p in zip(predrows+extra,pp):row[label]=p
                    if not smoke:
                        if f:
                            (O/f'cv{f}').mkdir(exist_ok=True)
                        dest=O if not f else O/f'cv{f}'
                        torch.save(dict(state=net.cpu().state_dict(),mu=mu,scale=scale,seed=seed,
                          model=typ,augmentation=aug,calibration=poly.convert().coef.tolist(),
                          input='512 points, 120 ns; standardized wave',steps=STEPS),dest/(label+'.pt'))
                    hist.append(dict(fold=f,method=label,train_thicknesses=len(ids),input_records=ids.size,steps=100 if smoke else STEPS,center=mu,scale=scale,final_batch_loss=loss))
                    print(f'fold={f} {label} loss={loss:.6g}, elapsed={time.time()-t:.1f}s',flush=True)
        if not smoke:
            if extra:save(O/f'receiver_fold{f}.csv',extra)
            save(O/f'trainlog{f}.csv',hist);save(out,predrows)
if __name__=='__main__': main('--smoke' in sys.argv,'--eager' in sys.argv)
