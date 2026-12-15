"""Reproduce archived augmentation, then package only simulated descriptors."""
from pathlib import Path
import argparse,sys,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from lu_swdnet.features import descriptors

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',type=Path,default=ROOT.parent/'研究归档_20261213/models')
    args=ap.parse_args()
    source=args.source.resolve()
    sys.path.insert(0,str(source))
    from mixed_check import generate
    h,f,c,pk,x=generate()
    x=x.cpu().numpy().reshape(-1,512)
    with np.load(source/'input/cache.npz') as cache, np.load(source/'input/receiver.npz') as rec:
        modes=['spot3','spot10','late2','noise20']
        h=np.r_[h,np.tile(cache['hs'],4)]
        f=np.r_[f,np.tile(cache['foldid'],4)].astype(int)
        c=np.r_[c,np.repeat(modes,len(cache['hs']))]
        pk=np.concatenate([pk]+[rec[m+'_f'] for m in modes])
        x=np.vstack([x,*[rec[m+'_x'] for m in modes]])
    z=descriptors(x,pk)
    assert len(np.unique(h))==20 and np.isfinite(z).all()
    out=ROOT/'data';out.mkdir(exist_ok=True)
    np.savez_compressed(out/'acoustic_features.npz',h=h,fold=f,condition=c,peak=pk,features=z)
    files=[source/'input'/n for n in ('cache.npz','receiver.npz','design.csv','waves.npz','folds.csv')]
    files+=list(source.glob('*.py'))
    manifest={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    report=dict(source_sha256=manifest,rows=len(h),thickness_groups=20,conditions={str(k):int(sum(c==k)) for k in np.unique(c)},
        data_sha256=hashlib.sha256((out/'acoustic_features.npz').read_bytes()).hexdigest(),
        observation='120 ns, 512 samples, slope-derived waveform; 22.77 um grating',
        limits='Frozen archived augmentation, not independent material-perturbed FEM. cache.npz contains measured arrays but only hs/foldid/wave/peak are used; packaged data contains no measured arrays.')
    (out/'provenance.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('rows','thickness_groups','conditions')},ensure_ascii=False),flush=True)

if __name__=='__main__': main()

