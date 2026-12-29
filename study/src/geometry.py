"""ZYX convention. World coordinates in m, nested rotations in rad. Batched Newton FK."""
import numpy as np
Z=2.15
OFFSET=np.array([2.,1.,1.3])
BASE=np.array([0.,0.,Z])
def ring(r,angles):
    a=np.deg2rad(angles)
    return r*np.stack([np.cos(a),np.sin(a),np.zeros(6)],axis=-1)
B=ring(1.55,[-10,10,110,130,230,250])
P=ring(1.15,[-50,50,70,170,190,290])
ZERO=np.linalg.norm(P+BASE-B,axis=1)
def rot(abc):
    a,b,c=np.moveaxis(abc,-1,0)
    ca,cb,cc=np.cos(abc).T if abc.ndim==2 else np.moveaxis(np.cos(abc),-1,0)
    sa,sb,sc=np.moveaxis(np.sin(abc),-1,0)
    return np.stack((cc*cb,cc*sb*sa-sc*ca,cc*sb*ca+sc*sa,
                     sc*cb,sc*sb*sa+cc*ca,sc*sb*ca-cc*sa,
                     -sb,cb*sa,cb*ca),axis=-1).reshape((*a.shape,3,3))
def skew(a):
    x,y,z=np.moveaxis(a,-1,0)
    o=np.zeros_like(x)
    return np.stack((o,-z,y,z,o,-x,-y,x,o),-1).reshape((*x.shape,3,3))
def hull(y):
    R=rot(np.stack([y[...,1],y[...,2],y[...,0]*0],axis=-1))
    t=R@OFFSET-OFFSET
    t[...,2]+=y[...,0]
    return t,R
def legs(q,A,jac=False):
    r=P@A.swapaxes(-1,-2)
    w=q[...,None,:]+r-B
    ell=np.linalg.norm(w,axis=-1)
    if jac:
        u=w/ell[...,None]
        return ell-ZERO,np.concatenate((u,np.cross(r,u)),axis=-1)
    return ell-ZERO
def references(y,length):
    t,R=hull(y)
    A=R.swapaxes(-1,-2)
    q=(A@(BASE-t)[...,None])[...,0]
    ref,J=legs(q,A,True)
    # Differential map from six leg residuals at the reference to tip/rotation in world.
    Jinv=np.linalg.inv(J)
    D=R@Jinv[...,:3,:]
    W=R@Jinv[...,3:,:]
    T=D-skew(np.array([length,0.,0.]))@W
    return ref,T,W
def fk(x):
    q=np.broadcast_to(BASE,(*x.shape[:-1],3)).copy()
    A=np.broadcast_to(np.eye(3),(*x.shape[:-1],3,3)).copy()
    for it in range(12):
        val,J=legs(q,A,True)
        if abs(x-val).max()<1e-9:break
        d=np.linalg.solve(J,(x-val)[...,None])[...,0]
        q+=d[...,:3]
        A=rot(d[...,3:])@A
    if abs(x-legs(q,A)).max()>1e-7:raise ArithmeticError('FK branch failed')
    return q,A,J
def evaluate(y,x,length):
    t,R=hull(y)
    q,A,J=fk(x)
    r=np.array([length,0.,0.])
    err=t+(R@(q+A@r)[...,None])[...,0]-BASE-r
    U=R@A
    tilt=np.rad2deg(np.arccos(np.clip(U[...,2,2],-1,1)))
    yaw=np.rad2deg(np.arctan2(U[...,1,0],U[...,0,0]))
    return err,tilt,yaw,np.linalg.cond(J)
