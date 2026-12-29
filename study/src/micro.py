"""Differentiate the causal hold and the ten physical servo steps inside each move."""
from tangent import *
from intersample import LAG1,LAG2,COUPLING,CubicSpline,actual_metrics,scores
import lifted,robust
import json
from concurrent.futures import ProcessPoolExecutor
def setting(dom):return (.001 if dom=='G' else .004),.1
def load_segment(name,start,seconds,seed,total):
    y,m,r,_,_,noise=data(name,start,total,seed)
    fine=CubicSpline(np.arange(len(y)),y,axis=0)(np.arange(seconds*200)/10)
    sl=slice(0,seconds*20+1)
    y,m,r,noise=[a[sl] if len(a)>seconds*20 else np.vstack((a,a[-1])) for a in [y,m,r,noise]]
    d,b=plant('base')
    domain=name[0]
    with np.load(ROOT/'models'/f'{domain}.npz') as model:
        prev=pred(m,model['B'])
        v=np.r_[model['mimo'],1.]
    ell,T,W=geo.references(prev,6.)
    return fine,y,m,r,noise,d,b,prev,v,ell,T,W
def tangent_micro(dom,i,sec=210,direction=None):
    fine,y,m,r,noise,d,b,prev,v,ell,T,W=load_segment(f'{dom}{i:02}',70,sec,3170+i,210)
    reg,tail=setting(dom)
    ell[:,1:5]+=change(prev,m,v)
    D=jac(prev[:,1:5])/UNITS
    feat=feature(m)
    F,G=lifted.lift(d,True)
    I=np.eye(30)
    H=np.zeros((6,42));H[:,12:18]=np.eye(6)
    M=np.zeros((7,6,npar))
    est=np.zeros((6,npar))
    # Store only derivatives of z, x, and the forty-eight most recent inputs implicitly.
    J0=np.zeros((len(y)-1,4,6,npar),dtype='float64')
    L,R=limits('base')
    idx=np.arange(6)
    def tape(k,P,B,h,v0,guard,prior):
        nonlocal est
        ix=np.flatnonzero(abs(v0)>=R-1e-9)
        jx=np.flatnonzero(abs(ctrl.A@v0+np.tile(h[2],5))>=L-1e-9)
        C=np.vstack((I[ix],ctrl.A[jx]))
        carry=H.copy()
        if len(C):
            LHS=np.block([[P,C.T],[C,np.zeros((len(C),len(C)))]])
            try:J=np.linalg.solve(LHS,np.eye(len(LHS))[:,:6]).T
            except np.linalg.LinAlgError:J=np.linalg.pinv(LHS)[:6]
            gain=J[:,:30]
            if len(jx):carry[:,12:18]-=J[:,30+len(ix):]@np.eye(6)[jx%6]
        else:gain=np.linalg.solve(P,I[:,:6]).T
        S=gain@B.T
        carry-=S@F.reshape(-1,42)
        carry[:,12:18]+=reg*gain[:,:6]
        carry[:,18:24]-=reg*gain[:,:6]
        J=(S[:,6:30].reshape(6,4,6).transpose(1,0,2)@D[k]).transpose(1,0,2).reshape(6,12)
        old=M[0].copy()
        M[0]=.25*old+.75*est
        U=carry@M.reshape(42,npar)+(J[:,:,None]*feat[k]).reshape(6,npar)
        hit=abs(guard)>1e-10
        if np.any(hit):
            center=np.clip(r[k],-L,L)
            j=np.argmax(abs(h[2]-center))
            rad=2*abs(np.clip(r[max(0,k-47):k+1],-L,L)-center).max()
            dr=.975*np.sign(h[2,j]-center[j])*M[2,j] if .975*abs(h[2,j]-center[j])>rad else 0.
            U[hit]=-np.sign(guard[hit,None])*dr
        est=F[0]@M.reshape(42,npar)
        est[abs(prior)>=L]=0.
        M[0]=old
        u=M[d+1,idx];prev0=M[d+2,idx]
        J0[k]=M[0],M[1],prev0,u
        M[0]=F[0]@M.reshape(42,npar)
        for j0 in range(10):
            a=prev0+((j0+.5)/10)*(u-prev0)
            M[1]=a+LAG1*(M[1]-a)
        M[3:]=M[2:6];M[2]=U
    x,dis,peak=lifted.run(y,m,r,noise,d,b,reg,tail,ell,T,W,True,tape)
    q,A0,J=geo.fk(x)
    t,R0=geo.hull(fine)
    V=R0@A0
    g=np.array([6.,0,0])
    H0=np.linalg.inv(J)
    T0=R0@H0[:,:3]-geo.skew(V@g)@(R0@H0[:,3:])
    e=t+(R0@(q+A0@g)[...,None])[...,0]-geo.BASE-g
    w=np.stack([V[:,2,1]-V[:,1,2],V[:,0,2]-V[:,2,0],V[:,1,0]-V[:,0,1]],axis=1)*.5
    Jw=.5*(np.trace(V,axis1=1,axis2=2)[:,None,None]*np.eye(3)-V)@(R0@H0[:,3:])
    # Exact partial-period map. Store current states, then propagate one sample.
    Y,Z,P0,P1=np.eye(4)[:,:,None]*np.ones((1,1,6))
    basis=[]
    for i0 in range(10):
        basis.append(Y)
        a=P0+((i0+.5)/10)*(P1-P0)
        Y=Y+(1-LAG2)*(a-Y)+COUPLING*(Z-a)
        Z=a+LAG1*(Z-a)
    basis=np.stack(basis).transpose(2,0,1)
    mats=np.zeros((3,npar+1,npar+1))
    keep=None
    def gram(A):
        A=A.reshape(-1,npar+1)
        return A.T@A
    checks=[]
    for ix in range(100,len(J0),50):
        Z0=(basis[None]@J0[ix:ix+50].transpose(0,2,1,3)).transpose(0,2,1,3).reshape(-1,6,npar)
        sl=slice(ix*10,ix*10+len(Z0))
        E=np.concatenate((T0[sl]@Z0,e[sl,:,None]),axis=-1)
        if direction is not None:checks.append(Z0@direction)
        O=np.concatenate((Jw[sl]@Z0,w[sl,:,None]),axis=-1)
        mats[0]+=gram(E);mats[2]+=gram(O)
        if keep is not None:E=np.concatenate((keep,E))
        mats[1]+=gram(np.diff(E,n=2,axis=0)*100)
        keep=E[-2:].copy()
    if direction is not None:
        X=[]
        for sign in [1,-1]:
            e1=ell.copy();e1[:,1:5]+=change(prev,m,np.r_[direction*sign*2e-7,1])
            X.append(lifted.run(y,m,r,noise,d,b,reg,tail,e1,T,W,True)[0])
        fd=(X[0]-X[1])[1000:]/4e-7
        a=np.concatenate(checks)
        return np.linalg.norm(fd-a)/np.linalg.norm(a)
    return mats/(len(x)-1000)
def task(a):
    dom,i=a
    mat=tangent_micro(dom,i)
    print(dom,i,np.sqrt(mat[:,-1,-1])*[1000,400,57.3],flush=True)
    np.save(OUT/f'tan_{dom}{i}_micro_6.npy',mat)
def fit_micro(dom):
    # Use fixed hyperparameters from the single-rate record-wise calibration.
    import extension
    q=extension.strict[dom]
    eta,trust,w=map(float,q.split('_')[1:])
    v,info=robust.robust_fit(dom,eta,trust,w,'micro')
    np.save(OUT/f'micro_{dom}.npy',v)
    (OUT/f'micro_{dom}.json').write_text(json.dumps(info,indent=2))
    return info
def run_case(a):
    name,start,seed=a
    dom=name[0]
    fine,y,m,r,noise,d,b,prev,v,ell,T,W=load_segment(name,start,65,seed,125)
    ell[:,1:5]+=change(prev,m,np.load(OUT/f'micro_{dom}.npy'))
    X,diff,peak=lifted.run(y,m,r,noise,d,b,*setting(dom),ell,T,W,True)
    e,tilt,_=actual_metrics(fine,X)
    return dict(name=name,domain=dom,start=start,seed=seed,mode='micro',discrepancy=diff,subpeak=peak,**scores(e,tilt,X,200))
if __name__=='__main__':
    import sys,csv
    if sys.argv[1]=='train':
        with ProcessPoolExecutor(4) as ex:list(ex.map(task,[(dom,i) for dom in 'GH' for i in sources(dom)]))
    if sys.argv[1] in ('train','solve'):
        for dom in 'GH':print(fit_micro(dom))
    if sys.argv[1]=='test':
        import formal
        with ProcessPoolExecutor(10) as ex:
            out=list(ex.map(run_case,[(key,start,12131+i+o) for start,o in [(500,0),(675,200)] for i,key in enumerate(formal.G+formal.H)]))
        with (OUT/'micro.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
    if sys.argv[1]=='check':
        a=np.random.default_rng(91).normal(size=npar);a/=np.linalg.norm(a)
        for dom in 'GH':
            diff=tangent_micro(dom,1,20,a);print(dom,diff)
            assert diff<.005
