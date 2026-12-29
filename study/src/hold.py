"""Post-hoc higher-rate actuator trial. Causal holds use only arrived setpoints."""
from intersample import *
from online import Gangway
def coefficients(kind,d,b,sub=10):
    # Subcommand is piecewise constant over each of sub micro intervals.
    q=(np.arange(sub)[:,None]+.5)/sub
    w=(1-b)**((sub-1-np.arange(sub)[:,None])/sub)
    w/=w.sum(0)
    mu=(w*q).sum(0)
    nu=(w*q*(1-q)).sum(0)
    A=np.ones_like(w)
    if kind=='zoh':B=C=A*0
    elif kind=='line':B=-(1-q)*A;C=A*0
    elif kind=='center':B=(q-.5)*A;C=-.5*(1-q)*A
    elif kind=='ramp':B=q-mu;C=A*0
    elif kind=='moment':
        B=q-mu
        C=-(1-mu)*((1-q)-(1-mu)*q*(1-q)/nu)
    else:raise ValueError(kind)
    if kind=='moment':
        assert abs((w*B).sum(0)).max()<1e-12 and abs((w*C).sum(0)).max()<1e-12
    return B,C
def run_hold(y,m,r,noise,d,b,reg,tail,ell,T,W,kind):
    from numpy.lib.stride_tricks import sliding_window_view
    R,L=RATE,LIMIT
    ctrl.LIMIT=L;ctrl.RATE=R
    n=len(m)
    h=np.zeros((5,6));idx=np.arange(6)
    X=np.zeros(((n-1)*10+1,6))
    x=X[::10]
    s=np.zeros((n+6,6))
    r=np.clip(r,-L,L)
    v=abs(sliding_window_view(np.pad(r,((47,0),(0,0)),mode='edge'),48,axis=0)-r[:,:,None]).max((1,2))
    F,G=reach.maps(d,b)
    Q=arrival.metric(T,W);Q[:,5:]*=tail
    box=ctrl.Box()
    z=np.zeros(6);est=z.copy()
    output=np.zeros_like(X)
    B1,B2=coefficients(kind,d,b)
    hits=np.zeros(len(X))
    for k in range(n-1):
        h[0]=.25*(x[k]+noise[k])+.75*est
        vf=F@h.ravel()-ell[k]
        B=(Q[k]@G).reshape(-1,30)
        P=B.T@G.reshape(-1,30)+reg*ctrl.SMOOTH
        g=B.T@vf.ravel()
        g[:6]-=reg*(h[1]-h[2])
        delta=box.solve(P,g,h[1])
        rad=max(.975*abs(h[1]-r[k]).max(),2*v[k])
        raw=np.clip(h[1]+np.clip(delta,-R,R),-L,L)
        s[k]=np.clip(raw,r[k]-rad,r[k]+rad)
        u=h[d,idx]
        est=np.clip(h[0]+np.clip(b*(u-h[0]),-R,R),-L,L)
        # At startup the unused trailing padding represents negative indices.
        u1=s[k-d-1,idx];u2=s[k-d-2,idx]
        aim=u+B1*(u-u1)+B2*(u-2*u1+u2)
        for i,targ in enumerate(aim):
            j=k*10+i
            a=np.maximum(-L,np.minimum(L,output[j]+np.maximum(-R/10,np.minimum(R/10,targ-output[j]))))
            hits[j+1]=(abs(a-targ)>1.e-10).sum()
            output[j+1]=a
            step=(1-LAG2)*(a-X[j])+COUPLING*(z-a)
            z=a+LAG1*(z-a)
            X[j+1]=np.maximum(-L,np.minimum(L,X[j]+np.maximum(-R/10,np.minimum(R/10,step))))
        h[2:]=h[1:4];h[1]=s[k]
    assert box.fails==0
    peak=abs(np.diff(output,axis=0)).max()*200
    assert peak<=.9+1e-9 and abs(output).max()<=L+1e-10
    assert abs(np.diff(X,axis=0)).max()*200<=.9+1e-9 and abs(X).max()<=L+1e-10
    return X[:-1],100*hits[1001:].mean()/6,peak
def group(args):
    name,seed,start,nsec,branch=args
    dom=name[0]
    if branch=='sensitivity':y,m,r,_,_,noise=pol.data(name,500,125,seed)
    else:y,m,r,_,_,noise=pol.data(name,start,nsec+1,seed)
    n=nsec*20
    yfine=CubicSpline(np.arange(len(y)),y,axis=0)(np.arange(n*10)/10)
    y,m,r,noise=[t[:n+1] for t in [y,m,r,noise]]
    d,b=pol.plant('base')
    reg,tail=tangent.setup(dom)
    with np.load(pol.ROOT/'models'/f'{dom}.npz') as ar:
        prev=arrival.pred(m,ar['B'])
        l,T,W=geo.references(prev,LENGTH)
        modes=['mimo','strict','main']
        coefs={key:np.r_[ar[key],1.] for key in modes}
    result=[]
    for mode in modes:
        e=l.copy()
        e[:,1:5]+=tangent.change(prev,m,coefs[mode])
        kinds=['line','center','moment','ramp','zoh'] if mode!='main' else ['moment','ramp']
        for kind in kinds:
            X,hits,peak=run_hold(y,m,r,noise,d,b,reg,tail,e,T,W,kind)
            err,tilt,residual=actual_metrics(yfine,X)
            for hz,skip in [(20,10),(200,1)]:
                info=scores(err[::skip],tilt[::skip],X[::skip],hz)
                result.append(dict(name=name,domain=dom,mode=mode,kind=kind,hz=hz,seed=seed,start=start,nsec=nsec,
                    subclip=hits,subpeak=peak,**info))
    return result
def batch(branch):
    names=formal.G+formal.H
    if branch=='sensitivity':
        jobs=[(key,12131+ix,500,65,branch) for ix,key in enumerate(names)]
    else:jobs=[(key,191202+ix,410,65,branch) for ix,key in enumerate(names) if key in formal.G+['H01','H05','H09','H13','H17','H21']]
    rows=[]
    with ProcessPoolExecutor(11) as pool,(OUT/f'hold_{branch}.csv').open('w',newline='') as f:
        for i,g in enumerate(pool.map(group,jobs)):
            if not i:w=csv.DictWriter(f,fieldnames=g[0]);w.writeheader()
            w.writerows(g);rows+=g;f.flush()
            print(i+1,flush=True)
    for dom in 'GH':
        for md,kind in dict.fromkeys([(r['mode'],r['kind']) for r in rows]):
            a=[r for r in rows if r['mode']==md and r['domain']==dom and r['hz']==200 and r['kind']==kind]
            print(dom,md,kind,*[round(float(np.mean([r[key] for r in a])),5) for key in ['pos','acc','tilt','subclip']])
if __name__=='__main__':batch('sensitivity')
