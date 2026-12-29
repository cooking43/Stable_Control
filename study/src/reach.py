from policy import *
from arrival import metric
import time
def maps(d,b):
    # [x_k,c_{k-1},..c_{k-4}] to free and 5 moves to response
    F=np.eye(30).reshape(5,6,30)
    G=np.eye(30).reshape(5,6,30).cumsum(0)
    free=[];action=[]
    a=F[0];u=np.zeros_like(a)
    for j in range(10):
        a=(1-b[:,None])*a+b[:,None]*F[np.maximum(1,d-j),np.arange(6)]
        u=(1-b[:,None])*u+b[:,None]*np.where((j>=d)[:,None],G[np.clip(j-d,0,4),np.arange(6)],0.)
        free.append(a);action.append(u)
    return np.stack(free),np.stack(action)
def optimize(d,b,ell,T,W,r,noise,scenario,reg=.001,tail=0.,gain=.25,guard=True,kind='plain',pen=0.,ang=2.25,tape=None):
    from numpy.lib.stride_tricks import sliding_window_view
    L,R=limits(scenario);ctrl.LIMIT=L;ctrl.RATE=R
    n=len(r)
    x=np.zeros((n,6));s=x.copy()
    idx=np.arange(6)
    r=np.clip(r,-L,L)
    v=abs(sliding_window_view(np.pad(r,((47,0),(0,0)),mode='edge'),48,axis=0)-r[:,:,None]).max((1,2))
    h=np.zeros((5,6))
    F,G=maps(d,b)
    Q=metric(T,W,ang)
    Q[:,5:]*=tail
    box=ctrl.Box()
    diag=np.zeros((n,5))
    est=np.zeros(6)
    if kind in ['K2','K3']:
        order=int(kind[-1])
        D=np.diff(np.concatenate((np.eye(30)[None,:6],F)),n=order,axis=0)
        Z=np.diff(np.concatenate((np.zeros_like(G[:1]),G)),n=order,axis=0)
        qa=pen*T[:,order-1:].swapaxes(-1,-2)@T[:,order-1:]
    for k in range(n-1):
        h[0]=gain*(x[k]+noise[k])+(1-gain)*est
        vf=F@h.ravel()-ell[k]
        B=(Q[k]@G).reshape(-1,30)
        P=B.T@G.reshape(-1,30)+reg*ctrl.SMOOTH
        g=B.T@vf.ravel()
        g[:6]-=reg*(h[1]-h[2])
        if kind=='world':
            ZZ=np.diff(T[k]@G,n=2,axis=0).reshape(-1,30)
            vv=np.diff((T[k]@vf[:,:,None])[:,:,0],n=2,axis=0)
            P+=pen*ZZ.T@ZZ;g+=pen*ZZ.T@vv.ravel()
        elif kind in ['K2','K3']:
            B=(qa[k]@Z).reshape(-1,30)
            P+=B.T@Z.reshape(-1,30)
            g+=B.T@(D@h.ravel()).ravel()
        delta=box.solve(P,g,h[1])
        rad=max(.975*abs(h[1]-r[k]).max(),2*v[k])
        raw=np.clip(h[1]+np.clip(delta,-R,R),-L,L)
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
        if tape is not None:tape(k,P,B,h,box.last,s[k]-raw,step,b*(u-h[0]))
        diag[k]=np.mean(abs(step)>R+1e-9),np.mean(abs(delta)>=R-1e-6),float(abs(raw-s[k]).max()>1e-9),abs(s[k]-r[k]).max()-rad,0.
        h[2:]=h[1:4];h[1]=s[k]
    return x,np.vstack((s[:-1],s[-2])),diag,box
