"""Weighted ridge and conjugate Gaussian last-layer posterior.
A thickness group has total weight one; augmentations are correlated
pseudo-observations. Intervals are approximate, conditional on the encoder.
"""
import numpy as np

def fit_head(features, target, weights, alpha):
    scale=np.sqrt(np.average(features**2,axis=0,weights=weights)).clip(1e-8)
    phi=features/scale
    precision=phi.T@(weights[:,None]*phi)+alpha*np.eye(phi.shape[1])
    chol=np.linalg.cholesky(precision)
    inverse=np.linalg.solve(chol.T,np.linalg.solve(chol,np.eye(len(chol))))
    coef=inverse@(phi.T@(weights*target))
    return dict(scale=scale,coef=coef,inverse=inverse,alpha=float(alpha))

def predict_head(head,features,sigma2=None):
    phi=features/head['scale']
    mean=phi@head['coef']
    if sigma2 is None: return mean
    variance=sigma2*(1+np.einsum('ij,jk,ik->i',phi,head['inverse'],phi))
    return mean,np.sqrt(np.maximum(variance,0))

def validation_sigma2(head,features,target,weights,floor=1e-4):
    mean,unit_sd=predict_head(head,features,1.)
    return max(float(np.average(((target-mean)/unit_sd)**2,weights=weights)),floor**2)

