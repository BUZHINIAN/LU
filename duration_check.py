"""Training-duration check. Match original 2000 updates then continue at final LR."""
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
def fit(typ,x,y,ids,seed,allx,steps,graph=True,monitor=None):
    # One row per training thickness per step. The first column holds nominal records.
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    choice=rng.integers(1,ids.shape[1],size=(steps,len(ids))) if ids.shape[1]>1 else np.zeros((steps,len(ids)),int)
    choice[rng.random(choice.shape)<.25]=0
    if monitor is not None:
        extra=rng.integers(1,ids.shape[1],size=(4000,len(ids)))
        extra[rng.random(extra.shape)<.25]=0
        choice=np.vstack([choice,extra])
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
    if monitor is not None:
        rates=torch.cat([rates,rates[-1].expand(4000)])
        steps+=4000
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
        if monitor is not None and k+1 in (100,250,500,1000,1500,2000,3000,4000,5000,6000):
            net.eval()
            with torch.inference_mode():
                pred=torch.cat([net(q) for q in allx.split(64)]).cpu().numpy().astype(float)*scale+mu
                monitor(k+1,pred)
            net.train()
    updates=int(next(iter(opt.state.values()))['step'].item())
    assert updates==steps and torch.isfinite(loss), (updates,steps,loss)
    net.eval()
    with torch.inference_mode():
        pred=torch.cat([net(q) for q in allx.split(64)]).cpu().numpy().astype(float)*scale+mu
    assert np.isfinite(pred).all()
    return pred,net,mu,scale,float(loss.item())

D=HERE/'duration'
D.mkdir(exist_ok=True)
def run():
    ds=read(I/'design.csv')
    def field(key,dtype=float): return np.array([r[key] for r in ds],dtype=dtype)
    h=field('h_um');f=field('fold',int);c=field('condition',str);p=field('peak_MHz')
    x=torch.as_tensor(np.load(I/'waves.npz')['x'][:,None,:],device=DEVICE)
    start=time.time()
    print(DEVICE)
    for seed in SEEDS:
        for fold in range(1,6):
            nom=np.flatnonzero((f!=fold)&(c=='nominal'))
            hold=np.flatnonzero((f==fold)&(c!='train_shift'))
            ids=np.array([[i]+list(np.flatnonzero((h==h[i])&(c=='train_shift'))) for i in nom])
            assert ids.shape==(16,33) and not set(h[hold])&set(h[ids].flatten())
            target=h-Polynomial.fit(p[nom],h[nom],3)(p)
            ref=read(O/f'fold{fold}.csv')
            assert len(ref)==len(hold) and all(float(r['h_um'])==h[i] and r['condition']==c[i] for r,i in zip(ref,hold))
            conditions=['nominal','shift','dilation','noise_jitter']
            for typ in ('wavelet_attachment','os_attachment','tsla_attachment'):
                label=f'{typ}_aug_{seed}'
                out=D/f'cv{fold}_{label}.csv'
                if out.exists():continue
                rows=[]
                def check(step,pred):
                    assert np.isfinite(pred).all()
                    if step==2000:
                        reference=np.array([float(r[label]) for r in ref])
                        diff=np.max(abs(pred[:len(hold)]-target[hold]+h[hold]-reference))
                        print('max difference',diff)
                        assert diff<1e-5
                    err=abs(pred[:len(hold)]-target[hold])
                    train=abs(pred[len(hold):].reshape(ids.shape)-target[ids])
                    tr=.25*train[:,0].mean()+.75*train[:,1:].mean()
                    for condition in conditions:
                        for thickness in np.unique(h[hold]):
                            v=err[(c[hold]==condition)&(h[hold]==thickness)]
                            rows.append(dict(model=typ,seed=seed,fold=fold,step=step,condition=condition,h_um=thickness,mae_um=v.mean(),max_um=v.max(),train_mae_um=tr))
                fit(typ,x,target,ids,seed,x[np.r_[hold,ids.flatten()]],2000,monitor=check)
                assert len(rows)==160
                save(out,rows)
                print(f'{out.name} {time.time()-start:.1f} s')
if __name__=='__main__':run()
