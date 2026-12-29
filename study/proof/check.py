"""Self-contained ISS audit except for study/src and the simulation dependencies."""
import os
import sys
sys.dont_write_bytecode = True
from pathlib import Path
from fractions import Fraction as F
import hashlib
import json

for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
HERE=Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'src'))
import numpy as np
import geometry as geo
import policy
import arrival
from unittest.mock import patch

SEED=20261229
GEAR={'base':(F(60,100),F(45,1000)), 'tight':(F(38,100),F(225,10000)),
      'wide':(F(65,100),F(60,1000))}
REGIMES={'nominal':(F(1),F(98,100),F(3,10)),
         'coupled':(F(91,100),F(995,1000),F(1,10))}
A=F(975,1000)
BMIN,BMAX=F(13,100),F(7,10)
N=16384

def certificate():
    for kind,(limit,rate) in GEAR.items():
        assert 2*limit*(1-A)<=rate
        np.testing.assert_allclose(policy.limits(kind),[float(limit),float(rate)],rtol=0,atol=1e-15)
    mu=min([BMIN]+[r/(2*l) for l,r in GEAR.values()])
    assert mu==F(9,304)
    out={}
    for tag,(c,rho,eta) in REGIMES.items():
        chi=(c*BMIN-(1-c)*BMAX)/(c*BMIN+(1-c)*BMAX)
        theta=1-mu*(chi-eta/rho**3)
        assert theta<rho and A<=rho and eta<=1
        out[tag]=dict(mu=str(mu),chi=str(chi),rho=float(rho),eta=float(eta),
                      theta_exact=str(theta),theta=float(theta),margin=float(rho-theta))
    d,b=policy.plant('base')
    assert (d>=1).all() and (d<=4).all()
    assert b.min()*.82 >= float(BMIN) and b.max()*1.18 <=float(BMAX)
    out['profile_gain_bounds']=[float(b.min()*.82),float(b.max()*1.18)]
    return out

def norms(a):
    return np.max(abs(a),axis=-1)

def value(x,q,r,rho,eta):
    return np.maximum(eta*norms(x-r),
                      (rho**np.arange(4)*norms(q-r[:,None])).max(1))

def sample(rng,gear,kind):
    # Deliberately include incompatible old commands: the proof only needs the box.
    L,R=map(float,GEAR[gear])
    c0,rho,eta=map(float,REGIMES[kind])
    x=rng.uniform(-L,L,(N,6))
    q=rng.uniform(-L,L,(N,4,6))
    old=rng.uniform(-L,L,(N,6))
    diff=rng.normal(0,.004,(N,6))
    noise=rng.normal(0,.003,(N,6))
    diff[:N//2]=noise[:N//2]=0.
    r=np.clip(old+diff,-L,L)
    delta=norms(r-old)
    v=np.maximum(delta,rng.uniform(0,.6*L,N))
    v[:N//2]=0.
    rad=np.maximum(float(A)*norms(q[:,0]-r),2*v)
    lo=np.maximum(np.maximum(-L,q[:,0]-R),r-rad[:,None])
    hi=np.minimum(np.minimum(L,q[:,0]+R),r+rad[:,None])
    backup=float(A)*q[:,0]+(1-float(A))*r
    assert np.all((lo<=backup+1e-14)&(backup<=hi+1e-14))
    cmd=np.clip(rng.normal(0,2*L,(N,6)),lo,hi)
    q1=np.concatenate((cmd[:,None],q[:,:3]),axis=1)
    lam=rng.exponential(size=q.shape)
    lam/=lam.sum(1,keepdims=True)
    target=(q*lam).sum(1)
    b=rng.uniform(float(BMIN),float(BMAX),x.shape)
    un=b*(target-x)
    # Arbitrary positive split between the two neighbours.
    mix=rng.random(x.shape)
    u=c0*un+(1-c0)*(mix*np.roll(un,1,axis=1)+(1-mix)*np.roll(un,-1,axis=1))
    xp=np.clip(x+np.clip(u+noise,-R,R),-L,L)
    before=value(x,q,old,rho,eta)
    after=value(xp,q1,r,rho,eta)
    bound=np.maximum(rho*before+delta+eta*norms(noise),2*v)
    slack=bound-after
    assert slack.min()>-1e-12
    return dict(gear=gear,kind=kind,n=N,min_slack=float(slack.min()),
        max_zero_input_ratio=float((after[:N//2]/before[:N//2]).max()),
        saturated_fraction=float((abs(u+noise)>R).mean()))

def run_policy(rng,scenario,static,allocator=False):
    # Run the actual controller at deliberately aggressive, arbitrary raw goals.
    n=620
    limit,rate=policy.limits(scenario)
    d,b=policy.plant('base')
    goal=rng.normal(0,.7,(n,6))
    rraw=np.tile(rng.uniform(-.6,.6,(1,6)),(n,1))
    if not static:
        rraw+=np.cumsum(rng.normal(0,.004,rraw.shape),axis=0)
    noise=rng.normal(0,.0005,(n,6))
    if allocator:
        y=rng.uniform(-1,1,(n,4,3))*[.30,.08,.06]
        projected,K=arrival.allocation(y,d,6.)
        # Stress with a large residual on top of each physically admissible goal.
        x,cmd,_=arrival.simulate(d,b,goal+projected,K,rraw,noise,scenario=scenario,
                                gain=.25,guard=True)
    else:
        x,cmd,_=policy.sim(d,b,goal,rraw,noise,scenario=scenario,guard=True)
    r=np.clip(rraw,-limit,limit)
    hist=np.zeros((4,6))
    _,rho,eta=map(float,REGIMES['coupled' if scenario=='mismatch' else 'nominal'])
    old=r[0]
    initial=value(x[:1],hist[None],old[None],rho,eta).item()
    residuals=[]; guard=[]
    for k in range(n-1):
        cur=value(x[k:k+1],hist[None],old[None],rho,eta).item()
        v=abs(r[max(0,k-47):k+1]-r[k]).max()
        rad=max(.975*norms(hist[0]-r[k]),2*v)
        guard.extend([norms(cmd[k]-r[k])-rad,norms(cmd[k]-hist[0])-rate,
                      norms(cmd[k])-limit,norms(x[k+1]-x[k])-rate])
        hist[1:]=hist[:-1].copy()
        hist[0]=cmd[k]
        nxt=value(x[k+1:k+2],hist[None],r[k:k+1],rho,eta).item()
        residuals.append(nxt-max(rho*cur+norms(r[k]-old),2*v))
        old=r[k]
    assert max(guard)<1e-12 and max(residuals)<1e-12
    if static:
        assert nxt <= rho**(n-1)*initial+1e-12
    return dict(scenario=scenario,static=static,steps=n-1,gain=.25 if allocator else 1.,
                max_guard_residual=float(max(guard)),max_iss_residual=float(max(residuals)),
                initial=initial,final=nxt)

def geometry(rng):
    # Check both a zero-pose certificate and independent nonlinear FK samples.
    s=1.15
    np.testing.assert_allclose(np.linalg.norm(geo.P,axis=1),s)
    n=4096
    y=rng.uniform(-1,1,(n,3))*[.17,.04,.033]
    y[0]=0.
    t,R=geo.hull(y)
    A=R.swapaxes(-1,-2)
    pos=(A@(geo.BASE-t)[...,None])[...,0]
    target,J=geo.legs(pos,A,True)
    J[:,:,3:]/=s
    sigma=np.linalg.svd(J,compute_uv=False)[:,-1]
    lmin=(target+geo.ZERO).min(1)
    d0=.04
    M=np.sqrt(6)*(2/(lmin-np.sqrt(2)*d0)+1/s)
    assert (M*d0 < sigma).all()
    center=sigma-M*d0/2
    radius=d0*center
    gain=np.sqrt(1+(6/s)**2)/center
    ex=rng.normal(size=target.shape)
    ex*=((rng.uniform(.3,1.,n)*radius)/np.linalg.norm(ex,axis=1))[:,None]
    q,rot,_=geo.fk(target+ex)
    angle=np.arccos(np.clip((np.trace(rot@R,axis1=1,axis2=2)-1)/2,-1,1))
    dist=np.sqrt(np.sum((q-pos)**2,axis=1)+(s*angle)**2)
    assert dist.max()<=d0
    pe=geo.evaluate(y,target+ex,6.)[0]
    ratio=np.linalg.norm(pe,axis=1)/(gain*np.linalg.norm(ex,axis=1))
    assert (ratio<1+1e-8).all()
    return dict(n=n,zero_pose=dict(sigma=sigma[0],lmin=lmin[0],M=M[0],
                     radius=radius[0],tip_gain_6m=gain[0]),
                min_sample_radius=float(radius.min()),max_sample_gain=float(gain.max()),
                max_fraction_of_bound=float(ratio.max()),max_sample_pose_norm=float(dist.max()))

def check_nested(rng,profile):
    """Test physical arrivals and the weighted nested projections independently."""
    d,b=policy.plant(profile)
    length=6.
    n=255
    y=rng.uniform(-1,1,(n,3))*[.10,.035,.025]
    _,T,W=geo.references(y,length)
    Q=arrival.metric(T,W)
    delta=arrival.mask(Q,d)
    # Check metric self-adjointness, idempotence, orthogonality and partition.
    proj_err=[
        np.max(abs(delta.sum(1)-np.eye(6))),
        np.max(abs(Q[:,None]@delta-delta.swapaxes(-1,-2)@Q[:,None])),
        np.max(abs(delta@delta-delta))]
    for i in range(4):
        for j in range(i):
            proj_err.append(np.max(abs(delta[:,i]@delta[:,j])))
    assert max(proj_err)<1e-10
    # Independent forward simulation of each component for min(d_j,d_i+1).
    hist=rng.uniform(-.22,.22,(n,5,6))
    predicted=np.einsum('ihj,khj->kij',arrival.impulse(d,b),hist)
    actual=np.empty_like(predicted)
    for i in range(6):
        for j in range(6):
            u=hist[:,0,j]
            for k in range(min(d[i]+1,d[j])):
                u=(1-b[j])*u+b[j]*hist[:,d[j]-k,j]
            actual[:,i,j]=u
    impulse_error=np.max(abs(predicted-actual))
    assert impulse_error<1e-13
    # Each row of Y is an issue time, columns are true horizons 2 through 5.
    Y=rng.normal(size=(n,4,3))*[3e-5,1e-5,8e-6]
    legs=geo.references(Y,length)[0]
    ti=np.arange(5,n)
    # Freeze the differential geometry only, while leaving IK and forecasts
    # nontrivial. An in-process substitute is removed before the next test.
    Q0=Q[:1].copy()
    def constant(T,W,ang):
        return np.broadcast_to(Q0,(n,4,6,6))
    with patch.object(arrival,'metric',constant):
        goal,K=arrival.allocation(Y,d,length)
    structure_error=np.max(abs(K[:,d[None,:]<=d[:,None]]))
    assert structure_error<1e-12
    zero=np.zeros((n,6))
    xf,cf,diag=arrival.simulate(d,b,goal,K,zero,zero,guard=False)
    assert np.max(abs(diag[:,:3]))==0
    # Direct sum over the orthogonal increments at the SAME physical time.
    at=legs[ti[:,None]-np.arange(2,6),np.arange(4)]
    nested=np.einsum('hij,thj->ti',arrival.mask(Q0,d)[0],at)
    frozen_error=np.max(abs(xf[ti]-nested))
    wrong_time=np.max(abs(xf[ti]-np.einsum('hij,thj->ti',arrival.mask(Q0,d)[0],
                                          legs[ti[:,None]-np.arange(1,5),np.arange(4)])))
    assert frozen_error<1e-12 and wrong_time>1e-5
    # Vary the actual geometry. Assemble the row-triangular system by issue time.
    goal,K=arrival.allocation(Y,d,length)
    issue=ti[:,None]-d-1
    rows=K[issue,np.arange(6)]+np.eye(6)
    rhs=goal[issue,np.arange(6)]
    x,cmd,diag=arrival.simulate(d,b,goal,K,zero,zero,guard=False)
    assert np.max(abs(diag[:,:3]))==0
    arrival_error=np.max(abs(x[ti]-np.linalg.solve(rows,rhs[:,:,None])[:,:,0]))
    assert arrival_error<1e-12
    # The baseline uses each leg's own arrival time, without cross terms.
    goal,K=arrival.allocation(Y,d,length,mode='direct')
    x,cmd,diag=arrival.simulate(d,b,goal,K,zero,zero,guard=False)
    direct_error=np.max(abs(x[ti]-legs[issue,d-1,np.arange(6)]))
    assert np.max(abs(diag[:,:3]))==0 and direct_error<1e-12
    # Test the differential of the complete variable-geometry triangular map
    # at coinciding predictions. The projection derivative must cancel.
    perturb=rng.normal(size=(n,4,3))
    def output(epsilon):
        goal,K=arrival.allocation(y[:,None]+epsilon*perturb/arrival.UNITS,d,length)
        return np.linalg.solve(K+np.eye(6),goal[...,None])[...,0]
    eps=2e-6
    true_diff=(output(eps)-output(-eps))/(2*eps)
    dmap=arrival.jac(y)/arrival.UNITS
    linear=np.einsum('nhij,njk,nhk->ni',delta,dmap,perturb)
    linear_error=np.max(abs(true_diff-linear))
    assert linear_error<1e-7
    return dict(profile=profile,physical_times=len(ti),masked_coordinates=n,
                max_projector_error=float(max(proj_err)),impulse_error=float(impulse_error),
                triangular_error=float(structure_error),frozen_error=float(frozen_error),
                one_step_shift_error=float(wrong_time),varying_error=float(arrival_error),
                direct_error=float(direct_error),first_order_error=float(linear_error))

def audit_calibration(domain):
    """Rebuild each loss from predicted targets aligned at the physical time.

    This route does not build a 577-column lifted matrix and does not rely on
    cached training artifacts. Only this test needs the source training records.
    """
    d,_=policy.plant('base')
    M=arrival.calibrate(domain,d,6.)
    B=arrival.weights(M,2.25,.1,.4)
    theta=np.r_[B.transpose(2,0,1).ravel(),1.]
    cost={key:0. for key in 'PAIOS'}
    total=0
    records=[1,4,7] if domain=='G' else [1,5,9,13,17,21]
    lhs=np.zeros((3,48,48))
    rhs=np.zeros((3,48,10))
    prefix_diff=0.
    for i in records:
        y,m,*_=policy.data(f'{domain}{i:02}',70,210,3170+i)
        yp=arrival.pred(m,B)
        prefix_diff=max(prefix_diff,np.max(abs(yp[:370]-arrival.pred(m[:370],B))))
        _,T,W=geo.references(y,6.)
        J=arrival.jac(y)
        delta=arrival.mask(arrival.metric(T,W),d)
        use=np.arange(55,len(y)-10)
        for cut in np.array_split(use,5):
            errs=np.zeros((len(cut),6))
            for h in range(4):
                diff=yp[cut-h-2,h]-y[cut]
                errs+=(delta[cut,h]@J[cut]@diff[...,None])[...,0]
            tip=(T[cut]@errs[...,None])[...,0]
            rot=(W[cut]@errs[...,None])[...,0]
            for k,dist in [('P',tip),('A',np.diff(tip,2,axis=0)),('I',errs),
                           ('S',np.diff(errs,2,axis=0)),('O',rot)]:
                cost[k]+=np.sum(dist**2)
            total+=len(cut)
        # Explicit ordinary 10-step regression using each past sample separately.
        for j in range(3):
            inputs=(np.column_stack([m[use-lag,j] for lag in range(1,49)])-
                    m[use,j,None])*arrival.UNITS[j]
            labels=(np.column_stack([y[use+h,j] for h in range(1,11)])-
                    m[use,j,None])*arrival.UNITS[j]
            lhs[j]+=inputs.T@inputs
            rhs[j]+=inputs.T@labels
    rel={k:float(abs(cost[k]/total-theta@M[k]@theta)/max(1e-20,cost[k]/total))
         for k in cost}
    ridge=np.linalg.solve(lhs+1e-7*total*np.eye(48),rhs)
    ordinary_error=float(np.max(abs(ridge-M['B'])))
    assert max(rel.values())<1e-7 and ordinary_error<1e-7 and prefix_diff<1e-14
    return dict(domain=domain,records=len(records),samples=total,relative_loss_errors=rel,
                full_prefix_gap=float(prefix_diff),ordinary_gain_gap=ordinary_error)

if __name__=='__main__':
    rng=np.random.default_rng(SEED)
    result=dict(seed=SEED,exact=certificate(),
        checks=[sample(rng,g,c) for g in GEAR for c in REGIMES],
        controller=[run_policy(rng,g,s) for g in [*GEAR,'mismatch'] for s in (True,False)],
        geometry=geometry(rng),
        arrival_controller=[run_policy(rng,g,s,True) for g in [*GEAR,'mismatch'] for s in (True,False)],
        nested=[check_nested(rng,p) for p in ('base','sync','reverse')],
        calibration=[audit_calibration(p) for p in ('G','H')],
        source={k:hashlib.sha256((HERE.parent/'src'/k).read_bytes()).hexdigest()
        for k in ('policy.py','geometry.py','arrival.py')})
    content=json.dumps(result,indent=2)
    print(content)
    (HERE/'checks.json').write_text(content+'\n',encoding='utf8')
