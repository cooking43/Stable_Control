"""Independent direct recursions and reduced-space audit of reach.optimize.

Run from the project root with python -B study/proof/check_reach.py.
Random sequences are algebraic test fixtures, not performance benchmarks.
"""
import sys
sys.dont_write_bytecode=True
from check import (SEED,HERE,np,policy,geo,arrival,REGIMES,value,norms,hashlib,json)
from unittest.mock import patch
import reach

H=10
C=5
I=np.arange(6)
SHIFTS=np.arange(1,5)


def rollout(h,d,b,moves):
    """No matrix lifting. Use each raw command at its scheduled transition."""
    future=h[1]+np.cumsum(moves.reshape(C,6),axis=0)
    x=h[0].copy()
    trajectory=[]
    for j in range(H):
        u=np.array([h[delay-j,i] if j<delay else future[min(C-1,j-delay),i]
                    for i,delay in enumerate(d)])
        x=x+b*(u-x)
        trajectory.append(x)
    return np.array(trajectory)


def audit_maps(rng,profile):
    d,b=policy.plant(profile)
    F,G=reach.maps(d,b)
    err=0.
    for _ in range(128):
        h=rng.uniform(-.4,.4,(5,6))
        v=rng.uniform(-.03,.03,(5,6))
        err=max(err,abs(F@h.ravel()+G@v.ravel()-rollout(h,d,b,v)).max())
    # Compare first affected future sample with d_i+1+j for EVERY move.
    impulse=G.reshape(H,6,C,6)
    for i in I:
        for j in range(C):
            first=d[i]+j
            assert np.all(impulse[:first,i,j,i]==0.)
            assert impulse[first,i,j,i]==b[i]
            assert np.all(impulse[:,I!=i,j,i]==0.)
    assert err<1e-14
    return dict(profile=profile,trajectories=128,max_forward_error=float(err))


def audit_cost(rng,kind):
    # Intercept the native solver call but keep its real solution and trajectory.
    # Compare cost differences against an independent scalar time-domain loss.
    d,b=policy.plant('base')
    n=28
    Y=rng.uniform(-1,1,(n,H,3))*[.04,.008,.01]
    ell,T,W=geo.references(Y,6.)
    Q=arrival.metric(T,W)
    zero=np.zeros((n,6))
    tail=.17
    reg=.021
    pen=.33
    captured=[]
    original=reach.ctrl.Box.solve
    def observe(box,P,g,s):
        captured.append((P.copy(),g.copy(),s.copy()))
        return original(box,P,g,s)
    with patch.object(reach.ctrl.Box,'solve',observe):
        x,c,_,box=reach.optimize(d,b,ell,T,W,zero,zero,'base',reg=reg,tail=tail,
                                gain=1.,guard=False,kind=kind,pen=pen)
    assert box.fails==0
    worst=0.
    checks=0
    for k,(P,g,s) in enumerate(captured):
        h=np.vstack([x[k],*[c[k-j] if k>=j else np.zeros(6) for j in SHIFTS]])
        np.testing.assert_allclose(s,h[1],atol=1e-14)
        def cost(v):
            z=rollout(h,d,b,v)
            err=z-ell[k]
            tip=(T[k]@err[...,None])[...,0]
            rot=(W[k]@err[...,None])[...,0]
            delta=np.diff(np.vstack([h[1]-h[2],v.reshape(C,6)]),axis=0)
            per=np.sum(tip**2,axis=1)+2.25*np.sum(rot**2,axis=1)+.08*np.sum(err**2,axis=1)
            val=per[:5].sum()+tail*per[5:].sum()+reg*np.sum(delta**2)
            if kind=='world':
                val+=pen*np.sum(np.diff(tip,n=2,axis=0)**2)
            if kind in ('K2','K3'):
                order=int(kind[1])
                dz=np.diff(np.vstack([x[k],z]),n=order,axis=0)
                val+=pen*np.sum((T[k,order-1:]@dz[...,None])**2)
            return val
        base=cost(np.zeros(30))
        for _ in range(4):
            v=rng.normal(0,.009,30)
            actual=cost(v)-base
            expected=v@P@v+2*g@v
            worst=max(worst,abs(actual-expected)/max(1.,abs(actual),abs(expected)))
            checks+=1
    assert worst<1e-11
    return dict(kind=kind,cost_differences=checks,max_scaled_error=float(worst),
                constrained_solves=box.solves)


def audit_limit(rng,profile):
    d,b=policy.plant(profile)
    n=121
    Y=rng.uniform(-1,1,(n,H,3))*[1e-5,4e-6,4e-6]
    ell,T,W=geo.references(Y,6.)
    Q=arrival.metric(T,W)
    zero=np.zeros((n,6))
    goal,K=arrival.allocation(Y[:,1:5],d,6.)
    xa,ca,diaga=arrival.simulate(d,b,goal,K,zero,zero,guard=False,gain=1.)
    assert diaga[:,:3].max()==0
    F,G=reach.maps(d,b)
    omega=np.arange(1,6)[:,None]>d
    Dinv=np.kron(np.tril(np.ones((C,C))),np.eye(6))
    S=G[:5][omega]@Dinv
    assert np.linalg.matrix_rank(S)==np.sum(omega)==np.sum(5-d)
    Rinv=np.linalg.inv(S@S.T)
    full=np.zeros((n,30,30))
    for h0 in range(5):
        ix=slice(6*h0,6*h0+6)
        full[:,ix,ix]=Q[:,h0]
    M=full[:,omega.ravel()][:,:,omega.ravel()]
    eigmin=np.linalg.eigvalsh(M)[:,0]
    assert np.all(eigmin>=.08-1e-12)
    response=arrival.impulse(d,b)
    rows=[]
    for eps in (1e-2,1e-4,1e-6,1e-8,1e-10):
        x,c,diag,box=reach.optimize(d,b,ell,T,W,zero,zero,'base',reg=eps,
                                 tail=0.,gain=1.,guard=False,kind='plain')
        assert box.solves==box.fails==0 and diag[:,:3].max()==0
        err0=erre=gap=ratio=bound=0.
        for k in range(n-1):
            h=np.vstack([x[k],*[c[k-j] if k>=j else np.zeros(6) for j in SHIFTS]])
            landing=(response*h).sum(axis=1)
            triangular=(goal[k]-(K[k]*landing).sum(1)-(1-b)*landing.diagonal())/b
            vf=F[:5]@h.ravel()-ell[k,:5]
            g=(Q[k,:5]@vf[...,None])[...,0][omega]
            p=np.r_[h[1]-h[2],np.zeros(24)]
            z0=np.linalg.solve(M[k],-g)
            ze=np.linalg.solve(M[k]+eps*Rinv,-g+eps*Rinv@(S@p))
            def first(z):
                zs=np.zeros((5,6))
                zs[omega]=z
                return h[1]+zs[d,I]/b
            err0=max(err0,np.max(abs(first(z0)-triangular)))
            erre=max(erre,np.max(abs(first(ze)-c[k])))
            diff=np.linalg.norm(triangular-c[k])
            upper=eps*np.linalg.norm(Rinv@(S@p-z0))/(b.min()*eigmin[k])
            assert diff<=upper+1e-13
            gap=max(gap,diff)
            ratio=max(ratio,diff/upper)
            bound=max(bound,upper)
        assert err0<1e-12 and erre<1e-12
        rows.append(dict(reg=eps,zero_vs_triangular=float(err0),reduced_vs_native=float(erre),
                         same_history_norm_gap=float(gap),max_norm_bound=float(bound),
                         largest_fraction_of_bound=float(ratio),
                         trajectory_command_gap=float(np.max(abs(c-ca))),
                         trajectory_state_gap=float(np.max(abs(x-xa)))))
    gains=[q['same_history_norm_gap'] for q in rows]
    assert np.all(np.diff(gains)<0) and gains[-1]<1e-10
    assert rows[-1]['trajectory_command_gap']<1e-10
    # A change in the tail generally breaks the reduction even as reg tends to 0.
    _,c,_,box=reach.optimize(d,b,ell,T,W,zero,zero,'base',reg=1e-10,
                              tail=1.,gain=1.,guard=False)
    assert box.solves==0
    tailgap=np.max(abs(c-ca))
    return dict(profile=profile,steps=n-1,rank=int(omega.sum()),
                tail_one_vs_triangular=float(tailgap),limits=rows)


def audit_iss(rng,scenario,static):
    d,b=policy.plant('base')
    L,R=policy.limits(scenario)
    n=361
    # Deliberately inconsistent forecasts stress the actual guard; these are
    # neither test-set trajectories nor a measure of achievable performance.
    Y=rng.uniform(-1,1,(n,H,3))*[.09,.036,.024]
    ell,T,W=geo.references(Y,6.)
    ym=np.tile(np.array([.41,.021,-.018]),(n,1))
    if not static:
        ym+=np.cumsum(rng.normal(size=ym.shape)*[.004,.001,.001],axis=0)
    raw=geo.references(ym,6.)[0]
    noise=rng.normal(0,.00005,(n,6))
    tape=[]
    def record(k,P,B,h,v,edit,step,nominal):
        tape.append((h.copy(),v.copy(),edit.copy(),step.copy(),nominal.copy()))
    x,c,diag,box=reach.optimize(d,b,ell,T,W,raw,noise,scenario,reg=.001,tail=0.,
                              gain=.25,guard=True,kind='plain',tape=record)
    assert np.all(np.isfinite(c)) and len(tape)==n-1
    r=np.clip(raw,-L,L)
    q=np.zeros((4,6))
    _,rho,eta=map(float,REGIMES['coupled' if scenario=='mismatch' else 'nominal'])
    old=r[0]
    initial=value(x[:1],q[None],old[None],rho,eta).item()
    residuals=[]
    guard=[]
    estimates=[]
    physical=[]
    predicted=np.zeros(6)
    for k,(h,v,edit,step,nominal) in enumerate(tape):
        cur=value(x[k:k+1],q[None],old[None],rho,eta).item()
        var=abs(r[max(0,k-47):k+1]-r[k]).max()
        rad=max(.975*norms(q[0]-r[k]),2*var)
        # Check the exact interval projection, including rate and stroke.
        lo=np.maximum(np.maximum(-L,q[0]-R),r[k]-rad)
        hi=np.minimum(np.minimum(L,q[0]+R),r[k]+rad)
        assert np.all(lo<=hi+1e-14)
        guard.extend([norms(c[k]-r[k])-rad,norms(c[k]-q[0])-R,
                      norms(c[k])-L,norms(x[k+1]-x[k])-R,norms(x[k+1])-L,
                      norms(c[k]-np.clip(q[0]+v[:6],lo,hi))])
        estimate=.25*(x[k]+noise[k])+.75*predicted
        u=q[d-1,I]
        nominal_change=b*(u-estimate)
        predicted=np.clip(estimate+np.clip(nominal_change,-R,R),-L,L)
        estimates.extend([norms(h[0]-estimate),np.max(abs(h[1:]-q)),
                          norms(nominal-nominal_change)])
        if scenario=='mismatch':
            alt=q[np.where(d<4,d,2),I]
            frac=.25+.25*np.sin(.013*k+I)
            coupled=b*(1+.18*np.sin(.019*k+I))*(u+frac*(alt-u)-x[k])
            actual=.91*coupled+.045*(coupled[(I-1)%6]+coupled[(I+1)%6])
        else:
            actual=b*(u-x[k])
        xp=np.clip(x[k]+np.clip(actual,-R,R),-L,L)
        physical.extend([norms(x[k+1]-xp),norms(step-actual)])
        q=np.vstack([c[k],q[:3]])
        nxt=value(x[k+1:k+2],q[None],r[k:k+1],rho,eta).item()
        residuals.append(nxt-max(rho*cur+norms(r[k]-old),2*var))
        old=r[k]
    assert max(guard+residuals+estimates+physical)<1e-12
    if static:
        assert nxt<=rho**(n-1)*initial+1e-12
    return dict(scenario=scenario,static=static,steps=n-1,
                max_projection_or_box_residual=float(max(guard)),
                max_iss_residual=float(max(residuals)),plant_error=float(max(physical)),
                observer_and_history_error=float(max(estimates)),initial=initial,final=nxt,
                guard_edits=int(diag[:-1,2].sum()),
                constrained_solves=box.solves,solver_fallbacks=box.fails)


if __name__=='__main__':
    seed=SEED+1
    rng=np.random.default_rng(seed)
    profiles=('base','sync','reverse')
    result=dict(seed=seed,maps=[audit_maps(rng,p) for p in profiles],
                costs=[audit_cost(rng,k) for k in ('plain','world','K2','K3')],
                limits=[audit_limit(rng,p) for p in profiles],
                iss=[audit_iss(rng,g,s) for g in ('base','tight','wide','mismatch')
                     for s in (True,False)],
                source={k:hashlib.sha256((HERE.parent/'src'/k).read_bytes()).hexdigest()
                        for k in ('reach.py','control.py','arrival.py','policy.py','geometry.py')})
    content=json.dumps(result,indent=2)
    print(content)
    (HERE/'reach_checks.json').write_text(content+'\n',encoding='utf8')
