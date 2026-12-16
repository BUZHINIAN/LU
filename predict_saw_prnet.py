"""Reproduce all experimental inferences or check one take03-compatible file."""
from saw_prnet import O,SEEDS,SAWPRNet,descriptors,features,infer,torch,I,HERE,read,save,np,Polynomial
from scipy.io import loadmat
from scipy.signal import resample_poly,windows
from scipy.interpolate import PchipInterpolator
import argparse
def input_wave(v,dt):
    y=(v-v.mean())/np.std(v)
    assert np.isfinite(y).all()
    x=resample_poly(y,512,len(y),padtype='line');x=(x-x.mean())/x.std()
    freq=np.fft.rfftfreq(65536,dt)*1e-6
    z=abs(np.fft.rfft(y*windows.tukey(len(y),.2),n=65536))
    band=np.flatnonzero((freq>=120)&(freq<=220));k=band[z[band].argmax()]
    if k in [band[0],band[-1]]: raise ValueError('Peak at passband edge')
    l,m,r=np.log(z[k-1:k+2]+1.e-150)
    return x,freq[k]+freq[1]*.5*(l-r)/(l-2*m+r)
def evaluate(x,pk):
    ref=np.load(O/'cv0/both.npz')
    z=descriptors(x,pk)
    v=features(z,pk,ref,'both')
    ratio=np.linalg.norm(v,axis=1)/float(ref['maxnorm'])
    contrib=(v[:,:81]**2).sum(1)/np.maximum((v*v).sum(1),1e-15)
    base=Polynomial(ref['poly'])(pk)
    outside=(pk<min(ref['pk']))|(pk>max(ref['pk']))
    pred=[]
    for seed in SEEDS:
        net=SAWPRNet()
        net.load_state_dict(torch.load(O/f'cv0/both_{seed}.pt',map_location='cpu',weights_only=True))
        net.eval()
        assert net(torch.zeros(1,145)).item()==0
        pred.append(base+infer(net,v,float(ref['output_scale'])))
    return base,np.column_stack(pred),ratio,contrib,outside,v
def check():
    cache=np.load(I/'cache.npz')
    sites=read(I/'sites.csv');ref=read(O/'fold0.csv')
    pk=cache['meas_f']
    h0,hat,r,co,ex,v=evaluate(cache['meas_x'],pk)
    assert len(sites)==len(ref)==len(hat)==498
    err=abs(hat-np.array([[float(z[f'both_{seed}']) for seed in SEEDS] for z in ref])).max()
    assert err<1e-5
    sel=np.array([z['scan']=='20261109/take03' for z in sites])
    assert sel.sum()==200
    orig=loadmat(HERE/'plotdata/source_data.mat',simplify_cells=True)
    def process(v):
        xx,pp=zip(*(input_wave(a,2e-10) for a in v))
        return evaluate(np.array(xx),np.array(pp))
    recomputed=process(orig['ve'][199:800,:].T)
    raw_err=np.max(abs(recomputed[1]-hat[sel]))
    assert raw_err<1.e-4
    # Matched clock check. Use the same 0-120 ns segment with every second FE sample.
    decimated=process(cache['wave'][:,:1201:2])
    save(O/'sampling.csv',[dict(h_um=h,ratio=ratio,peak_cubic_um=x,raw_sa_um=y) for h,ratio,x,y in zip(cache['hs'],decimated[2],decimated[0],decimated[1].mean(1))])
    records=[]
    for j,s in enumerate(sites):
        assert (s['scan'],s['site_id'])==(ref[j]['scan'],ref[j]['site_id'])
        records.append(dict(scan=s['scan'],site=s['site_id'],x_mm=s['x_nominal_mm'],peak_MHz=pk[j],
           gmm=s['conditional_011_um'],cubic=h0[j],raw_sa=hat[j].mean(),seed_sd=hat[j].std(ddof=1),ratio=r[j],
           spectral_share=co[j],outside_freq=int(ex[j]),outside_norm=int(r[j]>1),flag='review' if ex[j] or r[j]>1 else 'within screened range'))
    save(O/'site_diagnostics.csv',records)
    print('Max diff reload and voltage',err,raw_err)
    print('Measured ratio, median share of spectrum and outside band',np.percentile(r[sel],[0,50,100]),np.median(co[sel]),ex[sel].sum())
    print('FEM at 0.2 ns range',np.percentile(decimated[2],[0,50,100]))
    rows=[x for f in range(1,6) for x in read(O/f'fold{f}.csv') if x['condition']=='noise_jitter']
    for outside in [0,1]:
        z=[x for x in rows if int(x['peak_outside_nodes'])==outside]
        print('outside',outside,len(z),np.mean([abs(float(x['h_um'])-float(x['cubic'])) for x in z]),np.mean([abs(float(x['h_um'])-float(x['both_'+str(seed)])) for x in z for seed in SEEDS]))
def single(path):
    t,v=loadmat(path,variable_names=['data'])['data'].T
    assert np.isfinite(v).all() and np.allclose(np.diff(t),2e-10,atol=1e-16)
    i=np.argmin(abs(t*1e9-41.8));v=v[i:i+601]
    assert len(v)==601 and abs(t[i]*1e9-41.8)<.11 and np.std(v)>0
    x,f=input_wave(v,2e-10);base,y,ratio,share,outside,_=evaluate(x[None],np.array([f]))
    table=np.loadtxt(I/'GMM_011_parameters.csv',delimiter=',',skiprows=1)
    print('Peak MHz',f,'conditional GMM [011] um',PchipInterpolator(table[::-1,1],table[::-1,0],extrapolate=False)(f))
    print('Feature ratio',ratio[0],'outside nodes',outside[0])
    if ratio[0]>1 or outside[0]:print('OUT OF DOMAIN: exploratory output only. Review peak and receiver.')
    print('Cubic um',base[0],'SAW-PRNet raw um',y.mean(),'seed SD',y.std(ddof=1))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--mat')
    args=parser.parse_args()
    if args.mat:single(args.mat)
    else:check()
