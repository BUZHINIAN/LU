"""Predict thickness from 120 ns waveform bank; no waveform reconstruction."""
from pathlib import Path
import argparse,sys,csv
import numpy as np
from numpy.polynomial import Polynomial
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from lu_swdnet import LUSWDNet
from lu_swdnet.features import descriptors,difference
from lu_swdnet.heads import predict_head

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--checkpoint',type=Path,required=True,help='One foldN_seedN folder; never a full-data fitted model')
    ap.add_argument('--input',type=Path,required=True,help='NPZ: x [N,512], peak_MHz [N], window_ns=120')
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    with np.load(args.input) as d:
        x=d['x'];peak=d['peak_MHz'];duration=float(d['window_ns'])
    if x.ndim!=2 or x.shape[1]!=512 or peak.shape!=(len(x),) or not np.isclose(duration,120):
        raise ValueError('Require N x 512 signals and matching peaks for a 120 ns window')
    if not np.isfinite(peak).all(): raise ValueError('Invalid peak frequency')
    with np.load(args.checkpoint/'outer_preprocess.npz') as d: ref={k:d[k] for k in d.files}
    with np.load(args.checkpoint/'outer_head.npz') as d: head={k:d[k] for k in d.files}
    feat=descriptors(x,peak)
    inp=difference(feat,peak,ref['peaks'],ref['features'],str(ref['mode'])=='global')/ref['input_scale']
    net=LUSWDNet(str(ref['mode']))
    net.load_state_dict(torch.load(args.checkpoint/'outer_encoder.pt',map_location='cpu',weights_only=True));net.eval()
    with torch.inference_mode():
        latent=net.forward_features(torch.tensor(inp,dtype=torch.float32)).numpy()
        linear=net(torch.tensor(inp,dtype=torch.float32)).numpy()
    correction,sd=predict_head(head,latent,float(head['sigma2']))
    base=Polynomial(ref['poly_coef'],domain=ref['poly_domain'],window=ref['poly_window'])(peak)
    mean=base+float(ref['output_scale'])*correction
    sd*=float(ref['output_scale'])
    rows=[dict(record_id=i,cubic_um=base[i],linear_um=base[i]+ref['output_scale']*linear[i],
               bayesian_um=mean[i],lower95_um=mean[i]-1.95996398454*sd[i],upper95_um=mean[i]+1.95996398454*sd[i],
               peak_outside_nodes=int(peak[i]<ref['peaks'].min() or peak[i]>ref['peaks'].max()),
               thickness_outside_training=int(mean[i]<min(ref['train_thickness']) or mean[i]>max(ref['train_thickness'])))
          for i in range(len(x))]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('Conditional simulation-based intervals; experimental accuracy is not established.')

if __name__=='__main__': main()

