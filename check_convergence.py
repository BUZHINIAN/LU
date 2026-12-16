"""Replay the original training exactly, then continue at its terminal LR. No checkpoint selection."""
from saw_prnet import SAWPRNet,HERE,O,SEEDS,STEPS,features,descriptors,torch,nn,np,math,Polynomial
from mixed_check import generate
import csv
D=HERE/'convergence'
D.mkdir(exist_ok=True)
def run():
    h,f,c,p,x=generate()
    z=descriptors(x.cpu().numpy(),p)
    with (D/'trace.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['fold','seed','step','batch_loss','train_loss','validation_loss','train_mixed_mae','validation_mixed_mae','validation_clean_mae','mixed_max','checkpoint_maxdiff'])
        for fold in range(1,6):
            nom=np.flatnonzero((f!=fold)&(c=='nominal'))
            ids=np.array([[i]+list(np.flatnonzero((h==h[i])&np.isin(c,['train_shift','train_scale','train_mix']))) for i in nom])
            assert ids.shape==(16,97) and np.all(f[ids]!=fold)
            ref=np.load(O/f'cv{fold}/both.npz')
            assert np.allclose(ref['pk'],np.sort(p[nom]))
            scale=float(ref['output_scale'])
            poly=Polynomial.fit(np.sort(p[nom]),h[nom[np.argsort(p[nom])]],3)
            inputs=torch.tensor(features(z,p,ref,'both'),dtype=torch.float32)
            truth=torch.tensor((h-poly(p))/scale,dtype=torch.float32)
            train=[np.flatnonzero((f!=fold)&(c==k)) for k in ['nominal','train_shift','train_scale','train_mix']]
            val=[np.flatnonzero((f==fold)&(c==k)) for k in ['nominal','shift','dilation','noise_jitter']]
            assert list(map(len,train))==[16,512,512,512] and list(map(len,val))==[4,64,64,64]
            assert not set(h[np.concatenate(train)])&set(h[np.concatenate(val)])
            for seed in SEEDS:
                rng=np.random.default_rng(seed)
                def batches(n):
                    choices=rng.integers(1,97,size=(n,len(ids)))
                    choices[rng.random(choices.shape)<.25]=0
                    return torch.from_numpy(ids[np.arange(len(ids)),choices])
                batches_all=torch.cat((batches(STEPS),batches(6000-STEPS)))
                torch.manual_seed(seed)
                net=SAWPRNet()
                opt=torch.optim.AdamW(net.parameters(),lr=1e-5,weight_decay=.0001,foreach=False)
                for k in range(6001):
                    if k:
                        lr=.001*(k/100 if k<=100 else .1+.45*(1+math.cos(math.pi*(k-100)/1900))) if k<=2000 else .0001
                        opt.param_groups[0]['lr']=lr
                        idx=batches_all[k-1]
                        opt.zero_grad(set_to_none=True)
                        loss=nn.functional.smooth_l1_loss(net(inputs[idx]),truth[idx])
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                        opt.step()
                    if k%50:continue
                    with torch.no_grad():
                        diff=''
                        if k==STEPS:
                            base=torch.load(O/f'cv{fold}/both_{seed}.pt',map_location='cpu',weights_only=True)
                            diff=max((v-base[a]).abs().max().item() for a,v in net.state_dict().items())
                            assert diff<1.e-6,diff
                        y=net(inputs)
                        L=nn.functional.smooth_l1_loss(y,truth,reduction='none').numpy()
                        err=abs(y-truth).numpy()*scale
                        avg=lambda groups:np.mean([L[ix].mean() for ix in groups])
                        writer.writerow([fold,seed,k,loss.item() if k else '',avg(train),avg(val),err[train[3]].mean(),err[val[3]].mean(),err[val[0]].mean(),err[val[3]].max(),diff])
                torch.save(net.state_dict(),D/f'continuation_{fold}_{seed}.pt')
                stream.flush()
                print(fold,seed,'complete',flush=True)
if __name__=='__main__':run()
