"""Nested cylinder subspaces and physical-time calibration."""
from policy import *
TAPS=np.arange(1,49)
UNITS=np.array([1.,2.,3.])
def hist(m):
    return ((m[np.maximum(np.arange(len(m))[:,None]-TAPS,0)]-m[:,None])*UNITS).transpose(0,2,1)
def mask(Q,d):
    prev=np.zeros_like(Q)
    out=[]
    for h in range(1,5):
        a=np.where(d<=h)[0]
        proj=np.zeros_like(Q)
        if len(a):
            proj[:,a]=np.linalg.solve(Q[:,a][:,:,a],Q[:,a])
        out.append(proj-prev)
        prev=proj
    return np.stack(out,axis=1)
def metric(T,W,ang=2.25):
    return T.swapaxes(-1,-2)@T+ang*(W.swapaxes(-1,-2)@W)+.08*np.eye(6)
def jac(y):
    I=np.eye(3)*1e-5
    def lengths(v):
        t,R=geo.hull(v)
        A=R.swapaxes(-1,-2)
        return geo.legs((A@(geo.BASE-t)[...,None])[...,0],A)
    return np.stack([(lengths(y+i)-lengths(y-i))/(2e-5) for i in I],axis=-1)
def calibrate(dom,d,length,ang=2.25):
    n=len(TAPS)*12+1
    mats={k:np.zeros((n,n)) for k in ['P','A','I','S','O','F']}
    f=np.zeros((3,len(TAPS),len(TAPS)))
    g=np.zeros((3,len(TAPS),10))
    total=0
    multiple=np.arange(2,6)
    for i in ([1,4,7] if dom=='G' else [1,5,9,13,17,21]):
        y,m,r,c,z,_=data(f'{dom}{i:02}',70,210,3170+i)
        ref,T,W=geo.references(y,length)
        D=jac(y)/UNITS
        C=mask(metric(T,W,ang),d)@D[:,None]
        ix=np.arange(55,len(y)-10)
        a=hist(m)
        f+=np.einsum('ijk,ijl->jkl',a[ix],a[ix],optimize=True)
        g+=np.einsum('ijk,ilj->jkl',a[ix],(y[ix[:,None]+np.arange(1,11)]-m[ix,None])*UNITS)
        for sub in np.array_split(ix,5):
            q=sub[:,None]-multiple
            X=a[q]
            err=(m[q]-y[sub,None])*UNITS
            def make(M):
                X0=M[:,:,:,:,None]*X[:,None]
                return np.concatenate((X0.reshape(len(X),M.shape[1],-1),np.einsum('nchk,nhk->nc',M,err)[:,:,None]),axis=2)
            def gram(k,X):
                b=X.reshape(-1,n)
                mats[k]+=b.T@b
            U=C[sub].transpose(0,2,1,3)
            E=make(U)
            V=T[sub]@E
            gram('P',V);gram('A',np.diff(V,n=2,axis=0))
            gram('I',E);gram('S',np.diff(E,n=2,axis=0))
            gram('O',W[sub]@E)
            total+=len(sub)
    for k in mats:mats[k]/=total
    mats['B']=np.linalg.solve(f+1.e-7*total*np.eye(len(TAPS)),g)
    return mats
def get(dom,profile='base',length=6.,ang=2.25):
    fn=OUT/f'arr_{dom}_{profile}_{length:g}_{ang:g}.npz'
    if not fn.exists():np.savez(fn,**calibrate(dom,plant(profile)[0],length,ang))
    with np.load(fn) as fs:return dict(fs)
def pred(m,B):
    return m[:,None]+np.einsum('nji,jih->nhj',hist(m),B)/UNITS
def weights(M,o,s,a,reg=1e-7):
    Q=M['P']+o*M['O']+.08*M['I']+s*M['S']+a*M['A']
    Q[:-1,:-1]+=reg*np.eye(len(Q)-1)
    return fit(Q)[:-1].reshape(4,3,len(TAPS)).transpose(1,2,0)
def allocation(Y,d,length,ang=2.25,mode='project'):
    l,T,W=geo.references(Y,length)
    Q=metric(T,W,ang)
    K=np.zeros((len(l),6,6))
    goal=np.zeros((len(l),6))
    for i in range(1,5):
        g=np.where(d==i)[0];a=np.where(d<=i)[0]
        if not len(g):continue
        P=np.zeros_like(K)
        P[:,a]=np.linalg.solve(Q[:,i-1][:,a][:,:,a],Q[:,i-1,a])
        K[:,g]=P[:,g]
        goal[:,g]=l[:,i-1,g]
        if mode!='direct':
            goal[:,g]=(P[:,g]@l[:,i-1,:,None])[...,0]
    if mode=='direct':K[:]=np.eye(6)
    return goal,K-np.eye(6)
def impulse(d,b):
    # x_{k+h} forecast due to past commands, exact only for h<=d_i+1 when no new action contributes.
    A=np.zeros((6,5,6))
    for i in range(6):
        left=np.minimum(d,d[i]+1)
        A[i,0]=(1-b)**left
        for j in range(4):
            A[i,1+j]=np.where((d-1-j<left)&(d-1-j>=0),b*(1-b)**np.maximum(left-d+j,0),0.)
    return A
def simulate(d,b,goal,K,r,noise,scenario='base',gain=1.,guard=True):
    from numpy.lib.stride_tricks import sliding_window_view
    L,R=limits(scenario)
    n=len(r)
    x=np.zeros((n,6));s=x.copy()
    idx=np.arange(6)
    r=np.clip(r,-L,L)
    v=abs(sliding_window_view(np.pad(r,((47,0),(0,0)),mode='edge'),48,axis=0)-r[:,:,None]).max((1,2))
    h=np.zeros((5,6))
    a=1-b
    A=impulse(d,b)
    diag=np.zeros((n,5))
    est=np.zeros(6)
    for k in range(n-1):
        h[0]=gain*(x[k]+noise[k])+(1-gain)*est
        landing=(A*h).sum(axis=1)
        cross=(K[k]*landing).sum(axis=1)
        inp=(goal[k]-cross-a*landing.diagonal())/b
        lo=np.maximum(-L,h[1]-R);hi=np.minimum(L,h[1]+R)
        rad=max(.975*abs(h[1]-r[k]).max(),2*v[k])
        raw=np.clip(inp,lo,hi)
        s[k]=np.clip(raw,r[k]-rad,r[k]+rad) if guard else raw
        u=h[d,idx]
        est=np.clip(h[0]+np.clip(b*(u-h[0]),-R,R),-L,L)
        step=b*(u-x[k])
        if scenario=='mismatch':
            frac=.25+.25*np.sin(.013*k+idx)
            un=h[np.where(d<4,d+1,3),idx]
            step=b*(1+.18*np.sin(.019*k+idx))*((1-frac)*u+frac*un-x[k])
            step=.91*step+.045*(np.roll(step,1)+np.roll(step,-1))
        x[k+1]=np.clip(x[k]+np.clip(step,-R,R),-L,L)
        diag[k]=np.mean(abs(step)>R+1e-9),np.mean(abs(raw-inp)>1e-9),float(abs(raw-s[k]).max()>1e-9),abs(s[k]-r[k]).max()-rad,abs(inp-raw).max()
        h[2:]=h[1:4];h[1]=s[k]
    s[-1]=s[-2]
    return x,s,diag
if __name__=='__main__':
    import sys
    for dom in sys.argv[1:]:get(dom)
