"""Load the saved networks and verify all archived experimental predictions.
New data can be supplied as --mat file.mat with 'data' = [time_s, voltage] at 0.2 ns.
Window geometry must match take03. Outputs outside the interval are not clipped."""
from pathlib import Path
import argparse
import numpy as np
import torch
from scipy.io import loadmat
from scipy.signal import windows,resample_poly
from scipy.interpolate import PchipInterpolator
from catalog_blocks import make_catalog_regressor
from summarize_fig46 import KEYS
from prepare import I,HERE,read
O=HERE/'figure46'
def predict(x,frequency,folder=O):
    torch.set_num_threads(3)
    measured=torch.as_tensor(x[:,None],dtype=torch.float32)
    results={}
    for file in sorted(folder.glob('*.pt')):
        params=torch.load(file,map_location='cpu',weights_only=True)
        model=make_catalog_regressor(params['model'])
        model.load_state_dict(params['state'])
        model.eval()
        calib=np.polynomial.polynomial.polyval(frequency,params['calibration'])
        with torch.inference_mode():
            p=torch.cat([model(t) for t in measured.split(64)]).numpy().astype(float)*params['scale']+params['mu']
        p+=calib
        results[file.stem]=p
    assert len(results)==18
    results['cubic']=calib
    return results

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mat',type=Path)
    args=parser.parse_args()
    if not args.mat:
        d=np.load(I/'cache.npz');x=d['meas_x'];freq=d['meas_f']
        out=predict(x,freq); ref=read(O/'fold0.csv')
        error=max(np.max(abs(np.array([float(r[k]) for r in ref])-v)) for k,v in out.items())
        print('max model reload difference (um)',error)
        assert error<1e-4
        xs=np.load(I/'waves.npz')['x'];design=read(I/'design.csv');recv=np.load(I/'receiver.npz')
        for f in range(1,6):
            mask=[j for j,r in enumerate(design) if int(r['fold'])==f and r['condition']!='train_shift']
            v=d['foldid']==f
            ref=read(O/f'fold{f}.csv')+read(O/f'receiver_fold{f}.csv')
            xx=np.concatenate([xs[mask]]+[recv[k+'_x'][v] for k in ['spot3','spot10','late2','noise20']])
            ff=np.array([float(r['peak_MHz']) for r in ref])
            p=predict(xx,ff,O/f'cv{f}')
            err=max(np.max(abs(np.array([float(r[k]) for r in ref])-v)) for k,v in p.items())
            print('fold',f,'max reload difference (um)',err)
            assert err<1e-4
        return
    a=loadmat(args.mat,variable_names=['data'])['data']
    assert a.ndim==2 and a.shape[1]==2 and np.isfinite(a).all()
    t,v=a.T;dt=np.median(np.diff(t))
    assert abs(dt-2e-10)<1e-14 and np.allclose(np.diff(t),dt,rtol=1e-5,atol=1e-16)
    i=np.argmin(abs(t*1e9-41.8));v=v[i:i+601]
    assert len(v)==601 and abs(t[i]*1e9-41.8)<.11 and np.std(v)>0
    y=(v-v.mean())/np.std(v)
    x=resample_poly(y,512,len(y),padtype='line');x=(x-x.mean())/x.std()
    freq=np.fft.rfftfreq(65536,dt)*1e-6; z=abs(np.fft.rfft(y*windows.tukey(601,.2),n=65536))
    broad=np.flatnonzero((freq>=20)&(freq<=500));wide=freq[broad[z[broad].argmax()]]
    band=np.flatnonzero((freq>=120)&(freq<=220));k=band[z[band].argmax()]
    if k in [band[0],band[-1]]: raise ValueError('peak at passband edge')
    l,m,r=np.log(z[k-1:k+2]+1.e-150)
    peak=freq[k]+freq[1]*.5*(l-r)/(l-2*m+r)
    print('Peak (MHz)',peak,'wide-band maximum (MHz)',wide)
    if not 120<=wide<=220:print('FLAG: dominant peak outside selected band')
    table=np.loadtxt(I/'GMM_011_parameters.csv',delimiter=',',skiprows=1)
    gmm=PchipInterpolator(table[::-1,1],table[::-1,0],extrapolate=False)
    print('Nominal GMM [011] in um',gmm(peak))
    lim=np.load(I/'cache.npz')['peak']
    if not min(lim)<=peak<=max(lim):
        print('FLAG: peak outside simulation calibration range, ML omitted');return
    result=predict(x[None],np.array([peak]))
    print('Cubic (um)',result['cubic'][0])
    for mode in KEYS[1:]:
        p=np.array([result[mode+'_'+str(n)][0] for n in [42,2026,3407]])
        print(mode,'mean um',p.mean(),'seed SD um',p.std(ddof=1),'out of range',not 6<=p.mean()<=8)
if __name__=='__main__':main()
