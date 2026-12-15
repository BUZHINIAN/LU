"""Acoustic descriptors for the fixed 120 ns / 512-sample observation."""
import numpy as np
from scipy.signal import hilbert, windows

def descriptors(x,peak):
    x=np.asarray(x,dtype=float).reshape(-1,512)
    peak=np.asarray(peak)
    if len(x)!=len(peak) or not np.isfinite(x).all():
        raise ValueError('Invalid waveform bank')
    t=np.arange(512)*(120/512)
    kernel=np.exp(-2j*np.pi*.001*np.outer(t,np.arange(-40,41)))
    z=x*windows.tukey(512,.2)*np.exp(-2j*np.pi*.001*np.outer(peak,t))
    spectrum=abs(z@kernel)
    spectrum/=spectrum[:,40:41].copy().clip(1e-12)
    env=abs(hilbert(x,axis=-1))
    corr=np.fft.irfft(abs(np.fft.rfft(env,n=1024))**2,n=1024)
    return np.column_stack([spectrum,corr[:,4:257:4]/corr[:,0:1].clip(1e-12)])

def difference(feat,peak,p_ref,z_ref,global_ref=False):
    if global_ref: return feat-z_ref.mean(axis=0)
    if not np.all(np.diff(p_ref)>0): raise ValueError('Reference peaks must increase')
    hi=np.clip(np.searchsorted(p_ref,peak),1,len(p_ref)-1)
    lo=hi-1
    a=((peak-p_ref[lo])/(p_ref[hi]-p_ref[lo]))[:,None]
    return feat-(z_ref[lo]+a*(z_ref[hi]-z_ref[lo]))

