"""Vectorized Al/Si(100)[011] P-SV global matrix, units um, MHz, m/s, Pa."""
import numpy as np

E0, NU0, RHO0 = 6.913797286965428e10, .33124956931271576, 2699.972410077573
SI = (194.4e9,165.7e9,63.9e9,79.6e9)
def partial(C,rho,c,substrate):
    C11,C33,C13,C55=C
    a=C11-rho*c*c
    b=C55-rho*c*c
    d=a*C33+b*C55-(C13+C55)**2
    root=np.sqrt((d*d-4*C55*C33*a*b).astype(complex))
    q=np.sqrt(np.stack([(-d+root)/(2*C55*C33),(-d-root)/(2*C55*C33)],axis=1))
    if substrate:
        q=np.where(q.imag>0,q,-q)
        assert np.all(q.imag>1e-7)
    else:
        q=np.concatenate([q,-q],axis=1)
    s=np.asarray(C55).reshape(-1,1)
    u=(np.asarray(C13).reshape(-1,1)+s)*q
    v=-(a[:,None]+s*q*q)
    m=np.sqrt(abs(u)**2+abs(v)**2)
    u,v=u/m,v/m
    return q,np.stack([u,v],axis=1),np.stack([s*(q*u+v),np.asarray(C13).reshape(-1,1)*u+np.asarray(C33).reshape(-1,1)*q*v],axis=1)/1e11

def forward(h,relative,period=22.77):
    """relative columns: fractional perturbations of E, nu and density, NOT percentage points."""
    relative=np.atleast_2d(relative)
    assert relative.shape[1]==3
    h=np.atleast_1d(h)
    n=max(len(h),len(relative))
    h=np.broadcast_to(h,(n,))
    E,nu,rho=(np.broadcast_to(1+relative,(n,3))*[E0,NU0,RHO0]).T
    mu=E/(2*(1+nu)); la=E*nu/((1+nu)*(1-2*nu))
    Al=(la+2*mu,la+2*mu,la,mu)
    kh=2*np.pi*h[:,None]/period
    def loss(c):
        q,A,B=partial(Al,rho,c,False)
        _,U,T=partial(SI,2330.000466398071,c,True)
        ph=np.exp(-1j*kh*q*(q.imag<0))
        pe=np.exp(1j*kh*q*(q.imag>=0))
        M=np.zeros((n,6,6),complex)
        M[:,:2,:4]=B*ph[:,None]
        M[:,2:4,:4]=A*pe[:,None]
        M[:,4:,:4]=B*pe[:,None]
        M[:,2:4,4:]=-U; M[:,4:,4:]=-T
        sv=np.linalg.svd(M/np.linalg.norm(M,axis=1)[:,None],compute_uv=False)
        return sv[:,-1]/sv[:,0]
    left=np.full(n,3180.);right=np.full(n,4210.)
    # Golden section, one evaluation per iteration.
    r=(np.sqrt(5.)-1)/2
    a=right-r*(right-left);b=left+r*(right-left)
    fa,fb=loss(a),loss(b)
    for _ in range(49):
        mask=fa<fb
        left,right=np.where(mask,left,a),np.where(mask,b,right)
        x=np.where(mask,right-r*(right-left),left+r*(right-left))
        fx=loss(x)
        a,b=np.where(mask,x,b),np.where(mask,a,x)
        fa,fb=np.where(mask,fx,fb),np.where(mask,fa,fx)
    speed=(left+right)/2
    quality=loss(speed)
    if np.max(quality)>1e-7:
        raise RuntimeError(f"check branch or search bounds, singular ratio {max(quality)}")
    return speed/period

if __name__=="__main__":
    from pathlib import Path
    x=Path(__file__).parent/'input'/'GMM_011_parameters.csv'
    data=np.loadtxt(x,delimiter=',',skiprows=1)
    for delta,col in zip(np.vstack([np.zeros(3),np.repeat(np.eye(3),2,axis=0)*np.tile([-.01,.01],3)[:,None]]),[1,3,5,7,9,11,13]):
        err=np.max(abs(forward(data[:,0],delta)-data[:,col]))
        print('max discrepancy with MATLAB (MHz)',err)
        assert err<1e-5
