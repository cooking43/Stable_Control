"""Alternative deployment. Predict the intersample servo, not just the arrival index."""
from intersample import *
def lift(d,linear):
    # State at k = [x, z, c(k-1)...c(k-5)] and five vector move increments.
    n=42
    I=np.eye(n+30).reshape(-1,6,n+30)
    x,z=I[:2]
    commands=[I[2]+I[7:7+min(5,j+1)].sum(0) if j>=0 else I[1-j] for j in range(-5,10)]
    commands=np.stack(commands)
    rows=[]
    alpha=10
    for j in range(10):
        head=commands[5+j-d,np.arange(6)]
        prev=commands[4+j-d,np.arange(6)]
        for sub in range(alpha):
            u=head if not linear else prev+(sub+.5)/alpha*(head-prev)
            x=x+(1-LAG2[:,None])*(u-x)+COUPLING[:,None]*(z-u)
            z=u+LAG1*(z-u)
        rows.append(x)
    rows=np.stack(rows)
    return rows[:,:,:n],rows[:,:,n:]
def run(y,m,r,noise,d,b,reg,tail,ell,T,W,linear,tape=None):
    from numpy.lib.stride_tricks import sliding_window_view
    L,R=LIMIT,RATE
    ctrl.LIMIT=L;ctrl.RATE=R
    n=len(m)
    h=np.zeros((7,6));idx=np.arange(6)
    X=np.zeros(((n-1)*10+1,6))
    x=X[::10]
    s=np.zeros((n,6))
    r=np.clip(r,-L,L)
    v=abs(sliding_window_view(np.pad(r,((47,0),(0,0)),mode='edge'),48,axis=0)-r[:,:,None]).max((1,2))
    F,G=lift(d,linear)
    Q=arrival.metric(T,W);Q[:,5:]*=tail
    box=ctrl.Box()
    est=np.zeros(6)
    output=np.zeros_like(X)
    discrepancy=0.
    for k in range(n-1):
        h[0]=.25*(x[k]+noise[k])+.75*est
        free=F@h.ravel()
        vf=free-ell[k]
        B=(Q[k]@G).reshape(-1,30)
        P=B.T@G.reshape(-1,30)+reg*ctrl.SMOOTH
        g=B.T@vf.ravel()
        g[:6]-=reg*(h[2]-h[3])
        delta=box.solve(P,g,h[2])
        rad=max(.975*abs(h[2]-r[k]).max(),2*v[k])
        raw=np.clip(h[2]+np.clip(delta,-R,R),-L,L)
        s[k]=np.clip(raw,r[k]-rad,r[k]+rad)
        if tape is not None:tape(k,P,B,h,box.last,s[k]-raw,free[0])
        new=h[d+1,idx]
        last=h[d+2,idx]
        # z is deterministic from prior setpoints, not a measured hidden state.
        z=h[1]
        for i in range(10):
            j=k*10+i
            a=last+((i+.5)/10)*(new-last) if linear else new
            output[j+1]=a
            step=(1-LAG2)*(a-X[j])+COUPLING*(z-a)
            z=a+LAG1*(z-a)
            X[j+1]=np.clip(X[j]+np.clip(step,-R/10,R/10),-L,L)
        if linear:
            y0=h[0].copy()
            h[0]=x[k]
            discrepancy=max(discrepancy,abs(F[0]@h.ravel()-x[k+1]).max())
            h[0]=y0
        est=np.clip(free[0],-L,L)
        h[1]=z
        h[3:]=h[2:6]
        h[2]=s[k]
    assert box.fails==0
    peak=abs(np.diff(output,axis=0)).max()*200
    if linear:assert peak<=.9+1e-9 and discrepancy<1e-9
    assert abs(np.diff(X,axis=0)).max()*200<=.9+1e-9 and abs(X).max()<=L+1e-10
    return X[:-1],discrepancy,peak
def group(args):
    name,seed,start=args
    dom=name[0]
    y,m,r,_,_,noise=pol.data(name,start,125,seed)
    n=N
    yfine=CubicSpline(np.arange(len(y)),y,axis=0)(np.arange(n*10)/10)
    y,m,r,noise=[t[:n+1] for t in [y,m,r,noise]]
    d,b=pol.plant('base')
    reg,tail=tangent.setup(dom)
    with np.load(pol.ROOT/'models'/f'{dom}.npz') as ar:
        prev=arrival.pred(m,ar['B'])
        l,T,W=geo.references(prev,LENGTH)
        coefs={key:np.r_[ar[key],1.] for key in MODES}
    result=[]
    for mode in MODES:
        e=l.copy()
        e[:,1:5]+=tangent.change(prev,m,coefs[mode])
        for linear in [True,False]:
            X,err0,peak=run(y,m,r,noise,d,b,reg,tail,e,T,W,linear)
            err,tilt,residual=actual_metrics(yfine,X)
            for hz,skip in [(20,10),(200,1)]:
                info=scores(err[::skip],tilt[::skip],X[::skip],hz)
                result.append(dict(name=name,domain=dom,mode=mode,kind='line' if linear else 'step',hz=hz,seed=seed,start=start,
                    discrepancy=err0,subpeak=peak,**info))
    return result
if __name__=='__main__':
    jobs=[(key,12131+ix+offset,start) for start,offset in [(500,0),(675,200)] for ix,key in enumerate(formal.G+formal.H)]
    rows=[]
    with ProcessPoolExecutor(12) as pool,(OUT/'lifted.csv').open('w',newline='') as f:
        for i,g in enumerate(pool.map(group,jobs)):
            if not i:w=csv.DictWriter(f,fieldnames=g[0]);w.writeheader()
            w.writerows(g);rows+=g;f.flush()
            print(i+1,flush=True)
