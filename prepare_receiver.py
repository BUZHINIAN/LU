from prepare import I,HERE,encode
import numpy as np
from pathlib import Path
def receiver_inputs():
    import sys
    code=HERE.parent/'LoRA_MOMENT'
    sys.path.insert(0,str(code))
    from data import sha256,load_dataset
    from slope_observation import read_slope
    sim=Path.home()/'Desktop/comsol仿真/AlSi/25组数据保存/22.77'
    cache=np.load(I/'cache.npz');hs=cache['hs']
    arr={}
    for item in load_dataset(code/'datasets/pilot25_v1')['rows']:
        if item['split']=='test':continue
        h=round(float(item['h_um']),5); path=sim/Path(item['source']).name
        assert sha256(path)==item['source_sha256']
        for radius in [3,10]:
            _,sig=read_slope(path,radius)
            arr[h,radius]=sig[:1201]
    raw=cache['wave'][:,:1201]
    rng=np.random.default_rng(4121)
    noisy=raw+.1*raw.std(axis=1,keepdims=True)*rng.standard_normal(raw.shape)
    data={}
    for name,U in [('spot3',np.stack([arr[h,3] for h in hs])),('spot10',np.stack([arr[h,10] for h in hs])),('late2',cache['wave'][:,20:1221]),('noise20',noisy)]:
        X,F=encode(U)
        data[name+'_x']=X;data[name+'_f']=F
    np.savez_compressed(I/'receiver.npz',**data)

if __name__=='__main__':receiver_inputs()
