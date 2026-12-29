"""Joint causal arrival filters. All dimensions SI, except reporting."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import numpy as np
from scipy.signal import sosfiltfilt,butter
from scipy.interpolate import CubicSpline
from functools import lru_cache
import geometry as geo
import control as ctrl
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'result'
DT=.05
LAG=np.r_[1:17,18:33:2,36:49:4]  # 28 taps, maximum age 48
STD=np.array([.001,np.deg2rad(.015),np.deg2rad(.015)])
DEL=np.array([1,3,2,4,2,3])
TAU=np.array([.075,.12,.09,.145,.13,.10])
def plant(p):
    d=DEL.copy()
    tau=TAU.copy()
    if p=='sync':d[:]=2;tau[:]=.105
    if p=='reverse':d=d[::-1];tau=tau[::-1]
    return d,1-np.exp(-DT/tau)
@lru_cache(maxsize=48)
def load(name,interp='std'):
    if name[0]=='G' and interp!='raw':
        a=np.loadtxt(ROOT/'data'/'records'/(name+'.csv'),delimiter=',',skiprows=1)
        y=CubicSpline(a[:,0],a[:,1:])(np.arange(0,a[-1,0],DT))
    else:
        y=np.loadtxt(ROOT/'data'/'20Hz'/(name+'.csv'),delimiter=',',skiprows=1)[:,1:]
    if name[0]=='H' and interp!='raw':
        y=sosfiltfilt(butter(4,1.,fs=20,output='sos'),y,axis=0)
    return y-y[:1200].mean(axis=0)
def features(m,r):
    ix=np.maximum(np.arange(len(m))[:,None]-LAG,0)
    common=((m[ix]-m[:,None,:])*[1.,2.,3.]).reshape(len(m),-1)
    own=r[ix]-r[:,None,:]
    return common,own
def data(name,start,sec,seed,interp='std',level=1.):
    y=load(name,interp)[start*20:(start+sec)*20]
    assert len(y)==20*sec
    rng=np.random.default_rng(seed)
    m=y+rng.normal(size=y.shape)*STD*level
    r=geo.references(m,6.)[0]
    return y,m,r,*features(m,r),rng.normal(size=r.shape)*.00005*level
def design(dom,d,length=6.):
    p=4*len(LAG)
    n=6*p+1
    P,A,O,I,S=[np.zeros((n,n)) for _ in range(5)]
    F=np.zeros((3*len(LAG)+1,3*len(LAG)+1))
    Y=np.zeros((F.shape[0],30))
    samples=0
    for i in ([1,4,7] if dom=='G' else [1,5,9,13,17,21]):
        y,m,r,c,z,_=data(f'{dom}{i:02}',70,210,3170+i)
        ref,T,W=geo.references(y,length)
        ix=np.arange(55,len(y)-10)
        # Shared causal multi-horizon linear motion forecaster for all MPC branches
        feats=c[ix]
        F[:-1,:-1]+=feats.T@feats
        Y[:-1]+=feats.T@(y[ix[:,None]+np.arange(1,11)]-m[ix,None]).reshape(len(ix),-1)
        for sub in np.array_split(ix,5):
            q=sub[:,None]-d-1
            X=np.concatenate((c[q],z[q,:,np.arange(6)]),axis=-1)
            u=r[q,np.arange(6)]-ref[sub]
            def mat(M):
                out=np.empty((len(sub),3,n))
                out[:,:,:-1]=(M[sub,:,: ,None]*X[:,None]).reshape(len(sub),3,-1)
                out[:,:,-1]=(M[sub]@u[:,:,None])[:,:,0]
                return out
            def gram(B):
                b=B.reshape(-1,n)
                return b.T@b
            V=mat(T)
            P+=gram(V)
            A+=gram(np.diff(V,n=2,axis=0))
            O+=gram(mat(W))
            for j in range(6):
                sel=np.r_[j*p:(j+1)*p,n-1]
                U=np.column_stack((X[:,j],u[:,j]))
                I[np.ix_(sel,sel)]+=U.T@U
                # independent predicted leg errors and their derivatives
                D=np.diff(U,n=2,axis=0)
                S[np.ix_(sel,sel)]+=D.T@D
            samples+=len(sub)
    return {k:x/samples for k,x in dict(P=P,A=A,O=O,I=I,S=S,F=F[:-1,:-1],Y=Y[:-1]).items()}
def fit(M):
    return np.r_[np.linalg.solve(M[:-1,:-1],-M[:-1,-1]),1.]
def value(M,t):
    return t@M@t
def coef(m):
    return np.linalg.solve(m['F']+1e-7*np.eye(len(m['F'])),m['Y'])
def policy(m,margin=.35,ridge=1.e-7):
    P,A,O,I,S=[m[x] for x in 'PAOIS']
    reg=np.diag(np.r_[np.full(len(P)-1,ridge),0])
    Q=P+2.25*O+.08*I+reg
    U=I+reg
    ind=fit(U)
    first=fit(Q)
    # Use a fraction of the training improvement over independent prediction.
    budget=value(Q,first)+margin*(value(Q,ind)-value(Q,first))
    lo=0.;hi=1.
    while value(Q,fit(Q+hi*A)) < budget and hi<1e8:hi*=2
    for _ in range(28):
        mid=(hi+lo)/2
        if value(Q,fit(Q+mid*A)) <= budget:lo=mid
        else:hi=mid
    theta=fit(Q+lo*A)
    pol={'ind':ind,'joint':first,'jointA':theta,'legA':fit(Q+lo*S),
        'indA':fit(U+lo*S)}
    for f in [.01,.1,1.,10.,100.]:
        pol['q'+str(f)]=fit(Q+f*A)
    return pol,lo,budget,Q
def desired(t,r,c,z):
    B=t[:-1].reshape(6,-1)
    return r+c@B[:,:c.shape[1]].T+np.einsum('kji,ij->ki',z,B[:,c.shape[1]:])
def forecast(B,m,c):
    return m[:,None]+(c@B).reshape(-1,10,3)
def limits(scenario):
    if scenario=='tight':return .38,.45*DT
    if scenario=='wide':return .65,1.20*DT
    return .60,.90*DT
def sim(d,b,goal,r,noise,scenario='base',gain=1.,guard=True):
    from numpy.lib.stride_tricks import sliding_window_view
    L,R=limits(scenario)
    n=len(r)
    x=np.zeros((n,6));s=x.copy()
    idx=np.arange(6)
    r=np.clip(r,-L,L)
    v=abs(sliding_window_view(np.pad(r,((47,0),(0,0)),mode='edge'),48,axis=0)-r[:,:,None]).max((1,2))
    h=np.zeros((4,6))
    a=1-b
    weights=b*np.where(np.arange(4)[:,None]<d,a**np.arange(4)[:,None],0)
    # At k+d the contribution from most recent c(k-1) is b, oldest is b*a^(d-1).
    diag=np.zeros((n,5))
    for k in range(n-1):
        pred=a**d*(x[k]+noise[k])+(weights*h).sum(0)
        old=goal[k-1] if k else pred
        inp=(goal[k]-a*(gain*pred+(1-gain)*old))/b
        lo=np.maximum(-L,h[0]-R);hi=np.minimum(L,h[0]+R)
        rad=max(.975*abs(h[0]-r[k]).max(),2*v[k])
        raw=np.clip(inp,lo,hi)
        s[k]=np.clip(raw,r[k]-rad,r[k]+rad) if guard else raw
        u=h[d-1,idx]
        step=b*(u-x[k])
        if scenario=='mismatch':
            frac=.25+.25*np.sin(.013*k+idx)
            un=h[np.where(d<4,d,2),idx]
            step=b*(1+.18*np.sin(.019*k+idx))*((1-frac)*u+frac*un-x[k])
            step=.91*step+.045*(np.roll(step,1)+np.roll(step,-1))
        x[k+1]=np.clip(x[k]+np.clip(step,-R,R),-L,L)
        diag[k]=np.mean(abs(step)>R+1e-9),np.mean(abs(raw-inp)>1e-9),float(abs(raw-s[k]).max()>1e-9),abs(s[k]-r[k]).max()-rad,abs(inp-raw).max()
        h[1:]=h[:-1];h[0]=s[k]
    s[-1]=s[-2]
    return x,s,diag
def build(dom,profile='base',length=6.):
    fn=OUT/f'grams_{dom}_{profile}_{length:g}.npz'
    if not fn.exists():np.savez(fn,**design(dom,plant(profile)[0],length))
    with np.load(fn) as fs:return dict(fs)
if __name__=='__main__':
    import sys
    for dom in sys.argv[1:]:
        m=build(dom)
        pol,l,bu,Q=policy(m)
        print(dom,'lambda',l,'budget',bu)
        for k,t in pol.items():
            print(k,np.sqrt([value(M,t) for M in [Q,m['P'],m['A'],m['O']]])*[1000,1000,400,57.29578],np.linalg.norm(t))
