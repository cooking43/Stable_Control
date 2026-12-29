"""Active-face sensitivity of the receding regulator to causal forecast coefficients."""
from arrival import *
import reach
# Causal, 48 samples + current. Finer resolution close to the horizon.
edges=np.array([0,1,2,3,4,5,6,8,10,12,15,18,22,27,33,40,48])
nb=len(edges)-1
npar=3*4*3*nb
def feature(m):
    return (np.add.reduceat(hist(m),edges[:-1],axis=-1)/np.diff(edges)).reshape(len(m),-1)
def setup(dom):
    return (.00015,0.) if dom=='G' else (.003,.1)
def change(prev,m,t):
    delta=(feature(m)@t[:-1].reshape(12,-1).T).reshape(-1,4,3)/UNITS
    return (jac(prev[:,1:5])@delta[...,None])[...,0]
def tangent(dom,i,start,sec,prof='base',length=6.,smoke=False):
    d,b=plant(prof)
    reg,tail=setup(dom)
    y,m,r,_,_,noise=data(f'{dom}{i:02}',start,sec,3170+i)
    B=get(dom)['B']
    prev=pred(m,B)
    ell,T,W=geo.references(prev,length)
    if prof=='anchor':
        ell[:,1:5]+=change(prev,m,predictive_fit(dom))
    F,G=reach.maps(d,b)
    F=F.reshape(-1,30)
    A=ctrl.A
    D=jac(prev[:,1:5])/UNITS
    feat=feature(m)
    N=len(y)
    I=np.eye(30)
    H=np.zeros((6,30));H[:,6:12]=np.eye(6)
    state=np.zeros((5,6,npar))
    X=np.zeros((N,6,npar))
    est=np.zeros((6,npar))
    def tape(k,P,M,h,v,guard,step,step_est):
        nonlocal est
        state[0]=.25*X[k]+.75*est
        # KKT linearization wrt initial state and four forecast corrections.
        ix=np.flatnonzero(abs(v)>=.045-1e-9)
        jx=np.flatnonzero(abs(A@v+np.tile(h[1],5))>=.6-1e-9)
        if prof=='unconstr':ix=ix[:0];jx=jx[:0]
        C=np.vstack((I[ix],A[jx]))
        if len(C):
            L=np.block([[P,C.T],[C,np.zeros((len(C),len(C)))]])
            try:J=np.linalg.solve(L,np.eye(len(L))[:,:6]).T
            except np.linalg.LinAlgError:J=np.linalg.pinv(L)[:6]
            gain=J[:,:30]
            carry=H.copy()
            if len(jx):carry[:,6:12]-=J[:,30+len(ix):]@np.eye(6)[jx%6]
        else:
            gain=np.linalg.solve(P,I[:,:6]).T
            carry=H.copy()
        S=gain@M.T
        carry-=S@F
        carry[:,6:12]+=reg*gain[:,:6]
        carry[:,12:18]-=reg*gain[:,:6]
        J=(S[:,6:30].reshape(6,4,6).transpose(1,0,2)@D[k]).transpose(1,0,2).reshape(6,12)
        U=carry@state.reshape(30,npar)+(J[:,:,None]*feat[k]).reshape(6,npar)
        hit=abs(guard)>1e-10
        if np.any(hit):
            center=np.clip(r[k],-.6,.6)
            j=np.argmax(abs(h[1]-center))
            rad=2*abs(np.clip(r[max(0,k-47):k+1],-.6,.6)-center).max()
            dr=.975*np.sign(h[1,j]-center[j])*state[1,j] if .975*abs(h[1,j]-center[j])>rad else 0.
            U[hit]=-np.sign(guard[hit,None])*dr
        delayed=state[d,np.arange(6)]
        est=state[0]+(abs(step_est)<.045)[:,None]*b[:,None]*(delayed-state[0])
        est[abs(h[0]+np.clip(step_est,-.045,.045))>=.6]=0
        X[k+1]=X[k]+(abs(step)<.045)[:,None]*b[:,None]*(delayed-X[k])
        state[2:]=state[1:4]
        state[1]=U
    x,s,diag,box=reach.optimize(d,b,ell,T,W,r,noise,'base',reg,tail,tape=tape)
    assert not box.fails
    if smoke:return X,x,m,r,noise,prev
    q,A0,J=geo.fk(x)
    R=geo.hull(y)[1]
    V=R@A0
    H0=np.linalg.inv(J)
    T0=R@H0[:,:3]-geo.skew(np.einsum('nij,j->ni',V,np.array([length,0,0])))@(R@H0[:,3:])
    e=geo.evaluate(y,x,length)[0]
    E=np.concatenate((T0@X,e[:,:,None]),axis=-1)[100:]
    w=np.stack([V[:,2,1]-V[:,1,2],V[:,0,2]-V[:,2,0],V[:,1,0]-V[:,0,1]],axis=1)*.5
    # Exact derivative of skew-part orientation residual under left rotation
    Jw=.5*(np.trace(V,axis1=1,axis2=2)[:,None,None]*np.eye(3)-V)@(R@H0[:,3:])
    O=np.concatenate((Jw@X,w[:,:,None]),axis=-1)[100:]
    def gram(B):
        mat=B.reshape(-1,npar+1)
        return mat.T@mat/len(E)
    return np.stack((gram(E),gram(np.diff(E,n=2,axis=0)),gram(O)))
def calculate(dom,i,prof='base',length=6.):
    fn=OUT/f'tan_{dom}{i}_{prof}_{length:g}.npy'
    np.save(fn,tangent(dom,i,70,210,prof,length))
def sources(dom):return [1,4,7] if dom=='G' else [1,5,9,13,17,21]
@lru_cache(maxsize=32)
def measures(dom,prof='base',length=6.):
    return np.mean([np.load(OUT/f'tan_{dom}{i}_{prof}_{length:g}.npy') for i in sources(dom)],axis=0)
@lru_cache(maxsize=2)
def drift(dom):
    C=0.
    for i in sources(dom):
        y,m,*_=data(f'{dom}{i:02}',70,210,3170+i)
        V=feature(m)[100:]
        C+=V.T@V/len(V)
    return np.kron(np.eye(12),C/len(sources(dom)))
def design_policy(M,ratio=.25,reg=1e-6,pose=.5,dom='G',cost=0.):
    P,A,O=M
    Q=P+pose*O+np.diag(np.r_[np.full(npar,reg),0])
    if cost:Q[:-1,:-1]+=cost*drift(dom)
    low=value(Q,fit(Q))
    limit=low+ratio*(Q[-1,-1]-low)
    lo,hi=0.,1.
    while value(Q,fit(Q+hi*A))<limit and hi<1e5:hi*=2.
    for _ in range(32):
        a=(lo+hi)/2
        if value(Q,fit(Q+a*A))<=limit:lo=a
        else:hi=a
    t=fit(Q+lo*A)
    return t,lo,limit,Q
def job(a):calculate(*a)
@lru_cache(maxsize=2)
def predictive_fit(dom):
    B=get(dom)['B']
    XX=np.zeros((3*nb,3*nb)); XY=np.zeros((3*nb,12))
    for i in sources(dom):
        y,m,*_=data(f'{dom}{i:02}',70,210,3170+i)
        ix=np.arange(55,len(m)-10)
        target=(y[ix[:,None]+np.arange(2,6)]-pred(m,B)[ix,1:5])*UNITS
        X=feature(m)[ix]
        XX+=X.T@X+len(X)*1e-7*np.eye(3*nb)
        XY+=X.T@target.reshape(len(X),-1)
    return np.r_[np.linalg.solve(XX,XY).T.ravel(),1.]
if __name__=='__main__':
    import sys
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(9) as ex:
        list(ex.map(job,[(dom,i,prof,6.) for prof in sys.argv[1:] for dom in 'GH' for i in sources(dom)]))
