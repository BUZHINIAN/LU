"""Rebuild the experiment cache from the user's local 22.77 um records; keep the five non-development labels out."""
from pathlib import Path
import csv,sys
import numpy as np
from scipy.io import loadmat
from scipy.signal import hilbert,windows,resample_poly
from scipy.interpolate import CubicSpline
from scipy.stats import qmc
from gmm import forward,E0,NU0,RHO0
HERE=Path(__file__).resolve().parent
I=HERE/'input'
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def save(p,rows):
    with p.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def build_cache():
    code=HERE.parent/'LoRA_MOMENT'
    sys.path.insert(0,str(code))
    from data import process,sha256,load_dataset
    from slope_observation import read_slope
    sim=Path.home()/'Desktop/comsol仿真/AlSi/25组数据保存/22.77'
    fold={round(float(v['h_um']),5):int(v['fold']) for v in read(I/'folds.csv') if v['role']=='evaluate' and v['split']=='group_cv'}
    bank=[]
    for item in load_dataset(code/'datasets/pilot25_v1')['rows']:
        if item['split']=='test':continue
        path=sim/Path(item['source']).name
        assert sha256(path)==item['source_sha256']
        meta=loadmat(path,variable_names=['Lambda_um','probe_x_m','H1_um'])
        h=round(float(item['h_um']),5)
        assert np.isclose(meta['Lambda_um'].item(),22.77) and np.isclose(meta['H1_um'].item(),h)
        assert np.isclose(meta['probe_x_m'].item()*1e6,-159.39)
        t,w=read_slope(path,5.)
        assert np.max(abs(t[:1501]*1e9-np.arange(1501)/10))<1e-5
        x,f,*_=process(t,w,0,120,512)
        bank.append((h,fold[h],w[:1501],f[0]))
    assert len(bank)==20 and len(fold)==20
    hs,foldid,wave,peak=map(np.array,zip(*sorted(bank)))
    print("20 FEM records, slope peak limits (MHz)",min(peak),max(peak),flush=True)
    exp=Path.home()/'Desktop/大论文/实验数据'
    xs=[];peaks=[]
    sites=read(I/'sites.csv')
    for r in sites:
        file=exp/r['scan']/'ExpData'/(r['site_id']+' 1.mat')
        t,v=loadmat(file,variable_names=['data'])['data'].T
        start=int(np.argmin(abs(t*1e9-41.8)))
        x,f,*_=process(t,v,t[start]*1e9,t[start+600]*1e9,512)
        assert abs(f[0]-float(r['peak_MHz']))<1e-5
        xs.append(x);peaks.append(f[0])
    assert len(xs)==498
    np.savez_compressed(I/'cache.npz',hs=hs,foldid=foldid,wave=wave,peak=peak,meas_x=np.stack(xs),meas_f=peaks)

def encode(v):
    z=v-v.mean(axis=1,keepdims=True)
    z=z/np.sqrt((z*z).mean(axis=1,keepdims=True))
    f=np.fft.rfftfreq(65536,1e-10)/1e6
    ids=np.flatnonzero((f>=120)&(f<=220))
    amp=abs(np.fft.rfft(z*windows.tukey(z.shape[1],.2),n=65536,axis=1))[:,ids]
    k=np.argmax(amp,axis=1)
    assert k.min()>0 and k.max()<len(ids)-1
    a,b,c=np.log(amp[np.arange(len(k))[:,None],k[:,None]+[-1,0,1]]+1e-150).T
    freq=f[ids[k]]+.5*(a-c)/(a-2*b+c)*f[1]
    x=resample_poly(z,512,z.shape[1],axis=1,padtype='line')
    x-=x.mean(axis=1,keepdims=True)
    x/=np.sqrt((x*x).mean(axis=1,keepdims=True))
    return x.astype(np.float32),freq

def sobol(n,seed):
    return (qmc.Sobol(3,scramble=True,seed=seed).random_base2(n)*2-1)*.01

def generate():
    if not (I/'cache.npz').exists():build_cache()
    cache=np.load(I/'cache.npz')
    train=sobol(5,12345);test=sobol(4,777)
    assert len(np.unique(np.vstack([train,test]),axis=0))==48
    D=np.vstack([np.zeros((1,3)),train,test])
    H=cache['hs'];fo=cache['foldid']
    fr=forward(np.repeat(H,len(D)),np.tile(D,(len(H),1))).reshape(len(H),-1)
    dfr=fr-fr[:,0:1]
    rng=np.random.default_rng(801)
    xx=[];rows=[]
    for j,h in enumerate(H):
        w=cache['wave'][j];t=np.arange(len(w))*.1
        # Add a GMM frequency increment to the analytical signal, or rescale the full time axis.
        centered=w-w[:1201].mean()
        ph=hilbert(np.pad(centered,(500,500)))[500:-500]
        cs=CubicSpline(t,centered,extrapolate=False)
        tn=t[:1201]
        for mode,idx in [('nominal',[0]),('train_shift',range(1,33)),('shift',range(33,49)),('dilation',range(33,49)),('noise_jitter',range(33,49))]:
            idx=np.array(list(idx));df=dfr[j,idx,None]
            jitter=np.zeros(len(idx))
            if mode in ['nominal','train_shift','shift']:
                u=(ph[None,:1201]*np.exp(2j*np.pi*tn[None,:]*df*.001)).real
            else:
                if mode=='noise_jitter':jitter=rng.uniform(-2,2,len(idx))
                grid=(tn[None,:]-jitter[:,None])*(1+df/cache['peak'][j])
                u=cs(np.maximum(grid,0))
                u[grid<0]=-w[:1201].mean()
                if mode=='noise_jitter': u+=rng.normal(size=u.shape)*np.std(u,axis=1,keepdims=True)*.1
            assert np.isfinite(u).all()
            x,pk=encode(u)
            if mode=='nominal':assert abs(pk[0]-cache['peak'][j])<1e-6
            xx.append(x)
            for ii,k in enumerate(idx):
                E,nu,rho=(1+D[k])*[E0/1e9,NU0,RHO0]
                rows.append(dict(h_um=h,fold=int(fo[j]),condition=mode,material_id=k,E_GPa=E,nu=nu,rho_kg_m3=rho,
                    f_gmm_MHz=fr[j,k],delta_gmm_MHz=dfr[j,k],peak_MHz=pk[ii],jitter_ns=jitter[ii]))
    save(I/'design.csv',rows)
    np.savez_compressed(I/'waves.npz',x=np.vstack(xx))
    assert len(rows)==1620
    print("Rows",len(rows), "joint perturbations held out",len(test),flush=True)
if __name__=='__main__':generate()
