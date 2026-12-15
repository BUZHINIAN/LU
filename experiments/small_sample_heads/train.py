"""Nested thickness-group evaluation; fixed-epoch encoder plus paired heads."""
from pathlib import Path
import argparse,csv,json,sys,time,math,hashlib,platform
import numpy as np
from numpy.polynomial import Polynomial
import torch
from torch import nn
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from lu_swdnet import LUSWDNet
from lu_swdnet.features import difference
from lu_swdnet.heads import fit_head,predict_head,validation_sigma2

TRAIN_NAMES=['train_shift','train_scale','train_mix']
RECEIVER=['spot3','spot10','late2','noise20']

def csv_write(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)

def eval_weights(h,c):
    """Each condition equal, and each physical thickness equal within condition."""
    w=np.zeros(len(h))
    for name in np.unique(c):
        cm=c==name
        for v in np.unique(h[cm]):
            ids=cm&np.isclose(h,v,rtol=0,atol=1e-8)
            w[ids]=1/(len(np.unique(c))*len(np.unique(h[cm]))*ids.sum())
    assert np.isclose(w.sum(),1)
    return w

def setup(data,train_folds,mode):
    h,f,c,p,z=[data[k] for k in ('h','fold','condition','peak','features')]
    nom=np.flatnonzero(np.isin(f,train_folds)&(c=='nominal'))
    nom=nom[np.argsort(p[nom])]
    ids=np.flatnonzero(np.isin(f,train_folds)&np.isin(c,['nominal',*TRAIN_NAMES]))
    weights=np.zeros(len(ids))
    for v in h[nom]:
        g=np.isclose(h[ids],v,rtol=0,atol=1e-8)
        n=g&(c[ids]=='nominal');a=g&~n
        assert n.sum()==1 and a.sum()==96
        weights[n]=.25;weights[a]=.75/a.sum()
    assert np.isclose(weights.sum(),len(nom))
    poly=Polynomial.fit(p[nom],h[nom],3)
    baseline=poly(p);target=h-baseline
    output_scale=max(float(np.sqrt(np.average(target[ids]**2,weights=weights))),1e-8)
    raw=difference(z,p,p[nom],z[nom],mode=='global')
    scales=np.repeat([max(float(np.sqrt(np.average(np.mean(raw[ids,s]**2,axis=1),weights=weights))),1e-8)
                      for s in (slice(0,81),slice(81,145))],[81,64])
    x=(raw/scales).astype(np.float32)
    ref=dict(peaks=p[nom],features=z[nom],input_scale=scales,output_scale=output_scale,
             poly_coef=poly.coef,poly_domain=poly.domain,poly_window=poly.window,
             train_thickness=h[nom],train_folds=np.array(train_folds),mode=np.array(mode))
    return x,target/output_scale,baseline,ids,weights,ref

def fit_encoder(x,y,ids,weights,validation,epochs,batch_size,seed,mode,trace_path,scale,baseline,h):
    torch.manual_seed(seed)
    net=LUSWDNet(mode)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1e-4,foreach=False)
    tx=torch.from_numpy(x)
    ty=torch.tensor(y,dtype=torch.float32)
    tw=torch.tensor(weights/weights.mean(),dtype=torch.float32)
    train_ids=torch.from_numpy(ids)
    rng=np.random.default_rng(seed)
    trace=[];steps=0
    for epoch in range(1,epochs+1):
        warmup=min(5,epochs)
        ratio=epoch/warmup if epoch<=warmup else .1+.45*(1+math.cos(math.pi*(epoch-warmup)/max(epochs-warmup,1)))
        lr=.001*ratio
        opt.param_groups[0]['lr']=lr
        net.train()
        for order in np.array_split(rng.permutation(len(ids)),math.ceil(len(ids)/batch_size)):
            batch=train_ids[order]
            opt.zero_grad(set_to_none=True)
            loss=(nn.functional.smooth_l1_loss(net(tx[batch]),ty[batch],reduction='none')*tw[order]).mean()
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
            loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
            steps+=1
        net.eval()
        with torch.inference_mode():
            pred=net(tx).numpy().astype(float)
        tr_loss=float(np.average(nn.functional.smooth_l1_loss(torch.tensor(pred[ids]),torch.tensor(y[ids]),reduction='none').numpy(),weights=weights))
        row=dict(epoch=epoch,optimizer_step=steps,learning_rate=lr,train_loss=tr_loss,
                 train_mae_um=float(np.average(abs(pred[ids]-y[ids])*scale,weights=weights)),
                 validation_loss='',validation_mae_um='')
        if validation is not None:
            vi,vw=validation
            row['validation_loss']=float(np.average(nn.functional.smooth_l1_loss(torch.tensor(pred[vi]),torch.tensor(y[vi]),reduction='none').numpy(),weights=vw))
            row['validation_mae_um']=float(np.average(abs(pred[vi]-y[vi])*scale,weights=vw))
        trace.append(row)
    assert steps==epochs*math.ceil(len(ids)/batch_size)
    assert net(torch.zeros(1,145)).item()==0
    csv_write(trace_path,trace)
    with torch.inference_mode():
        latent=net.forward_features(tx).numpy().astype(float)
        original=net(tx).numpy().astype(float)
    return net,latent,original,trace

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--epochs',type=int)
    ap.add_argument('--folds',type=int,nargs='+')
    ap.add_argument('--seeds',type=int,nargs='+')
    ap.add_argument('--mode',choices=['both','spectrum','envelope','global'],default='both')
    ap.add_argument('--output',type=Path,default=ROOT/'outputs/small_sample_heads')
    args=ap.parse_args()
    protocol=json.loads((Path(__file__).parent/'protocol.json').read_text(encoding='utf-8'))
    epochs=args.epochs or protocol['epochs'];folds=args.folds or protocol['outer_folds'];seeds=args.seeds or protocol['seeds']
    if epochs<1 or any(f not in range(1,6) for f in folds): raise ValueError('Invalid settings')
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    if (output/'run.json').exists(): raise FileExistsError('Use a new output directory to preserve the prior run')
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    data_path=ROOT/'data/acoustic_features.npz'
    with np.load(data_path) as d: data={k:d[k] for k in d.files}
    h,f,c=data['h'],data['fold'],data['condition']
    code_paths=[Path(__file__),Path(__file__).parent/'protocol.json',*sorted((ROOT/'src/lu_swdnet').glob('*.py'))]
    run=dict(epochs=epochs,folds=folds,seeds=seeds,mode=args.mode,protocol=protocol,python=platform.python_version(),
             torch=torch.__version__,numpy=np.__version__,device='cpu',data_sha256=hashlib.sha256(data_path.read_bytes()).hexdigest(),
             code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in code_paths},
             status='running')
    (output/'run.json').write_text(json.dumps(run,indent=2),encoding='utf-8')
    started=time.time();all_predictions=[];tuning=[]
    for outer in folds:
        inner=outer%5+1
        for seed in seeds:
            folder=output/f'fold{outer}_seed{seed}';folder.mkdir(exist_ok=True)
            settings=[]
            for phase,train_folds in [('inner',[j for j in range(1,6) if j not in (outer,inner)]),
                                      ('outer',[j for j in range(1,6) if j!=outer])]:
                x,y,base,ids,w,ref=setup(data,train_folds,args.mode)
                assert not np.any(f[ids]==outer)
                assert not set(np.round(h[ids],8))&set(np.round(h[f==outer],8))
                vi=np.flatnonzero((f==inner)&~np.isin(c,[*TRAIN_NAMES,*RECEIVER]))
                vw=eval_weights(h[vi],c[vi])
                validation=(vi,vw) if phase=='inner' else None
                net,z,orig,trace=fit_encoder(x,y,ids,w,validation,epochs,protocol['batch_size'],seed,args.mode,
                                           folder/f'{phase}_training.csv',ref['output_scale'],base,h)
                torch.save(net.state_dict(),folder/f'{phase}_encoder.pt')
                np.savez_compressed(folder/f'{phase}_preprocess.npz',**ref)
                if phase=='inner':
                    candidates=[]
                    for alpha in protocol['lambda_grid']:
                        head=fit_head(z[ids],y[ids],w,alpha)
                        mae=float(np.average(abs(predict_head(head,z[vi])-y[vi])*ref['output_scale'],weights=vw))
                        candidates.append((mae,alpha,head))
                        tuning.append(dict(fold=outer,seed=seed,inner_fold=inner,alpha=alpha,validation_mae_um=mae))
                    _,alpha,head=min(candidates,key=lambda v:v[0])
                    sigma2=validation_sigma2(head,z[vi],y[vi],vw,protocol['sigma_floor'])
                    np.savez_compressed(folder/'inner_head.npz',**head,sigma2=sigma2)
                else:
                    head=fit_head(z[ids],y[ids],w,alpha)
                    np.savez_compressed(folder/'outer_head.npz',**head,sigma2=sigma2)
                    test=np.flatnonzero((f==outer)&~np.isin(c,TRAIN_NAMES))
                    ridge=predict_head(head,z[test])
                    bayes,sd=predict_head(head,z[test],sigma2)
                    assert np.array_equal(ridge,bayes) and np.isfinite(sd).all()
                    ridge_h=base[test]+ref['output_scale']*ridge
                    sd_h=ref['output_scale']*sd
                    preds=[]
                    for k,i in enumerate(test):
                        preds.append(dict(fold=outer,seed=seed,record_id=int(i),h_um=h[i],condition=c[i],
                            peak_MHz=data['peak'][i],cubic=base[i],original=base[i]+ref['output_scale']*orig[i],
                            ridge=ridge_h[k],bayesian=ridge_h[k],sd_um=sd_h[k],
                            lower95_um=ridge_h[k]-1.95996398454*sd_h[k],upper95_um=ridge_h[k]+1.95996398454*sd_h[k],
                            alpha=alpha,peak_outside_nodes=int(data['peak'][i]<ref['peaks'].min() or data['peak'][i]>ref['peaks'].max())))
                    csv_write(folder/'predictions.csv',preds);all_predictions+=preds
                settings.append(dict(phase=phase,train_folds=train_folds,train_groups=len(np.unique(h[ids])),rows=len(ids),
                    optimizer_steps=trace[-1]['optimizer_step'],first_train_loss=trace[0]['train_loss'],last_train_loss=trace[-1]['train_loss']))
            (folder/'selection.json').write_text(json.dumps(dict(alpha=alpha,sigma2=sigma2,inner_validation_fold=inner,phases=settings),indent=2),encoding='utf-8')
            print(f'Completed fold={outer} seed={seed} alpha={alpha:g} elapsed={time.time()-started:.1f}s',flush=True)
    csv_write(output/'predictions.csv',all_predictions)
    csv_write(output/'inner_selection.csv',tuning)
    run.update(status='completed',elapsed_seconds=time.time()-started,rows=len(all_predictions))
    (output/'run.json').write_text(json.dumps(run,indent=2),encoding='utf-8')
    print('COMPLETE',str(output),flush=True)

if __name__=='__main__': main()

