"""Audit active-set derivatives of the base-scenario, plain receding regulator.

The nominal scan and paired central finite differences use the solver settings
of the training run. Two step sizes distinguish numerical cancellation from
active-face switches. Counts refer to individual scalar constraints.
No controller, hyperparameter, or cached policy is written.
"""
import sys
sys.dont_write_bytecode=True
from check import SEED,HERE,np,policy,geo,arrival,hashlib,json
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import reach
import tangent as tn

A=np.kron(np.tril(np.ones((5,5))),np.eye(6))
R=.045
L=.6
ACTIVE=1.e-9


def ordinary(dom):
    path=policy.OUT/f'arr_{dom}_base_6_2.25.npz'
    if not path.exists():
        # No side effects when auditing a fresh checkout.
        return arrival.calibrate(dom,policy.plant('base')[0],6.)['B']
    with np.load(path) as fs:
        return fs['B']


def scan(source):
    dom,i=source
    reg,tail=tn.setup(dom)
    y,m,r,_,_,noise=policy.data(f'{dom}{i:02}',70,210,3170+i)
    prev=arrival.pred(m,ordinary(dom))
    ell,T,W=geo.references(prev,6.)
    d,b=policy.plant('base')
    count=dict(source=f'{dom}{i:02}',steps=len(y)-1,rate=0,stroke=0,guard=0,
               guard_moving=0,plant_rate=0,est_rate=0,est_stroke=0,rank_deficient=0,
               primal_without_dual=0,dual_without_primal=0,polish_attempts=0,
               max_polish_stationarity=0.,max_polish_primal=0.,max_polish_negative_dual=0.,
               unprojected_rate_excess=0.,unprojected_stroke_excess=0.)
    oldsolve=reach.ctrl.osqp.OSQP.solve
    oldpolish=reach.ctrl.polish
    last=None
    def spy(self,*a,**kw):
        nonlocal last
        res=oldsolve(self,*a,**kw)
        last=res.y.copy()
        return res
    def spy_polish(P,g,l,u):
        nonlocal last
        count['polish_attempts']+=1
        z=oldpolish(P,g,l,u)
        if z is None:return z
        C=np.vstack((np.eye(30),A))
        nz=(abs(C@z-l)<ACTIVE)|(abs(C@z-u)<ACTIVE)
        last=np.zeros(60)
        last[nz]=np.linalg.lstsq(C[nz].T,-(P@z+g),rcond=None)[0]
        sign=np.where(abs(C@z-u)<ACTIVE,1.,-1.)
        count['max_polish_stationarity']=max(count['max_polish_stationarity'],
                float(np.max(abs(P@z+g+C.T@last))))
        count['max_polish_primal']=max(count['max_polish_primal'],
                float(np.max(C@z-u)),float(np.max(l-C@z)))
        count['max_polish_negative_dual']=max(count['max_polish_negative_dual'],
                float(np.max(-last*sign)))
        return z
    def tape(k,P,M,h,v,guard,step,step_est):
        nonlocal last
        val=A@v+np.tile(h[1],5)
        ir=abs(v)>=R-ACTIVE
        il=abs(val)>=L-ACTIVE
        mask=np.r_[ir,il]
        count['rate']+=int(ir.sum())
        count['stroke']+=int(il.sum())
        if mask.any():
            C=np.vstack([np.eye(30)[ir],A[il]])
            count['rank_deficient']+=int(np.linalg.matrix_rank(C)<len(C))
        count['unprojected_rate_excess']=max(count['unprojected_rate_excess'],
                                              float(abs(v).max()-R))
        count['unprojected_stroke_excess']=max(count['unprojected_stroke_excess'],
                                                float(abs(val).max()-L))
        dual=abs(last)>1e-8 if last is not None else np.zeros(60,dtype=bool)
        last=None
        count['primal_without_dual']+=int(np.sum(mask&~dual))
        count['dual_without_primal']+=int(np.sum(~mask&dual))
        hit=int((abs(guard)>1e-10).sum())
        count['guard']+=hit
        if hit:
            center=np.clip(r[k],-L,L)
            var=abs(np.clip(r[max(0,k-47):k+1],-L,L)-center).max()
            if .975*abs(h[1]-center).max()>2*var:
                count['guard_moving']+=hit
        count['plant_rate']+=int((abs(step)>=R).sum())
        count['est_rate']+=int((abs(step_est)>=R).sum())
        count['est_stroke']+=int((abs(h[0]+np.clip(step_est,-R,R))>=L).sum())
    with patch.object(reach.ctrl.osqp.OSQP,'solve',spy), patch.object(reach.ctrl,'polish',spy_polish):
        x,c,diag,box=reach.optimize(d,b,ell,T,W,r,noise,'base',reg,tail,tape=tape)
    count.update(constrained=box.solves,fallback=box.fails)
    assert not box.fails, count
    return count


def residuals(y,x):
    e=geo.evaluate(y,x,6.)[0][100:]
    V=(geo.hull(y)[1]@geo.fk(x)[1])[100:]
    Z=.5*(V-V.swapaxes(1,2))
    w=Z[:,[2,0,1],[1,2,0]]
    return e,np.diff(e,2,axis=0),w


def check_direction(args):
    dom,i,eps=args
    start=70
    sec=15
    B=ordinary(dom)
    with patch.object(tn,'get',lambda *a,**kw:{'B':B}):
        y=policy.data(f'{dom}{i:02}',start,sec,3170+i)[0]
        X,x,m,r,noise,prev=tn.tangent(dom,i,start,sec,smoke=True)
        gram=tn.tangent(dom,i,start,sec)
        d,b=policy.plant('base')
        reg,tail=tn.setup(dom)
        ell,T,W=geo.references(prev,6.)
        e0=residuals(y,x)
        rng=np.random.default_rng(SEED+17+i)
        result=[]
        for rep in range(2):
            w=rng.normal(size=tn.npar)
            w/=np.linalg.norm(w)
            dl=tn.change(prev,m,np.r_[w,1.])
            predicted=X@w
            masks=[]
            def run(eps):
                pert=ell.copy()
                pert[:,1:5]+=eps*dl
                queue=[]
                def tape(k,P,B,h,v,edit,step,step_est):
                    queue.append(np.r_[abs(v)>=R-ACTIVE,
                                abs(A@v+np.tile(h[1],5))>=L-ACTIVE,
                                abs(edit)>1e-10,abs(step)>=R,abs(step_est)>=R,
                                abs(h[0]+np.clip(step_est,-R,R))>=L])
                z,c,_,box=reach.optimize(d,b,pert,T,W,r,noise,'base',reg,tail,tape=tape)
                assert not box.fails
                masks.append(np.array(queue))
                return z
            xp=run(eps)
            xm=run(-eps)
            fd=(xp-xm)/(2*eps)
            err=fd-predicted
            gap=float(np.linalg.norm(err)/np.linalg.norm(predicted))
            switches=int((masks[0]!=masks[1]).sum())
            metrics=[]
            for name,M,f0,fp,fm in zip(('tip','second_difference','rotation'),gram,e0,
                                      residuals(y,xp),residuals(y,xm)):
                derivative=(fp-fm)/(2*eps)
                target=M[-1,:-1]@w
                form=w@M[:-1,:-1]@w
                exact=np.sum(f0*derivative)/len(e0[0])
                numerical=np.sum(derivative**2)/len(e0[0])
                metrics.append(dict(name=name,analytic_linear=float(target),
                                    numerical_linear=float(exact),analytic_square=float(form),
                                    numerical_square=float(numerical),
                                    relative_square_error=float(abs(form-numerical)/form)))
            result.append(dict(eps=eps,active_entries=int(masks[0].sum()),
                          switched_entries=switches,state_relative_error=gap,
                          state_max_error=float(np.max(abs(err))),grams=metrics))
    return dict(source=f'{dom}{i:02}',start=start,sec=sec,epsilon=eps,directions=result)


def check_budget(dom):
    """Optional certificate for the selected training surrogate, not test RMS."""
    paths=[policy.OUT/f'tan_{dom}{i}_base_6.npy' for i in tn.sources(dom)]
    if not all(path.exists() for path in paths):
        return dict(domain=dom,status='no trained Gram cache')
    # Read the individual records, reconstruct the drift penalty and check the
    # returned multiplier directly against first-order optimality and budget.
    M=sum(np.load(path) for path in paths)/len(paths)
    t,lam,budget,Q=tn.design_policy(M,.10,1.e-6,.4,dom,.10)
    raw=M[0]+.4*M[2]
    fac=t[:-1].reshape(12,-1)
    penalty=0.
    for i in tn.sources(dom):
        m=policy.data(f'{dom}{i:02}',70,210,3170+i)[1]
        shifts=(tn.feature(m)[100:]@fac.T)
        penalty+=np.sum(shifts**2)/len(shifts)/len(paths)
    direct=float(t@raw@t+1.e-6*np.sum(t[:-1]**2)+.10*penalty)
    center=float(Q[-1,-1])
    lowest=center-Q[-1,:-1]@np.linalg.solve(Q[:-1,:-1],Q[:-1,-1])
    rhs=float(lowest+.10*(center-lowest))
    J=Q+lam*M[1]
    stat=float(np.linalg.norm((J@t)[:-1]))
    mu=float(np.linalg.eigvalsh(J[:-1,:-1])[0])
    assert mu>0 and lam>0 and abs(direct-t@Q@t)<1.e-12
    assert abs(rhs-budget)<1.e-12 and direct<=budget+1.e-12
    assert stat<1.e-9
    return dict(domain=dom,status='checked',regularized_cost=direct,
                reference_cost=center,minimum=float(lowest),budget=float(budget),
                lambda_value=float(lam),accel_proxy=float(t@M[1]@t),
                reference_accel_proxy=float(M[1,-1,-1]),
                half_gradient_norm=stat,smallest_eigenvalue=mu,
                approx_optimality_gap_bound=float((max(budget-direct,0.)+stat**2/mu)/lam),
                cache={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in paths})


if __name__=='__main__':
    src=[(dom,i) for dom in 'GH' for i in tn.sources(dom)]
    paths=[(dom,i,t) for dom,i in [('G',1),('G',4),('H',1),('H',9)] for t in (2e-7,2e-6)]
    with ProcessPoolExecutor(4) as ex:
        counts=list(ex.map(scan,src))
        for row in counts:print(row,flush=True)
        directions=list(ex.map(check_direction,paths))
    assert all(q['max_polish_stationarity']<1.e-9 and q['max_polish_primal']<1.e-9 and
               q['max_polish_negative_dual']<1.e-9 for q in counts)
    assert all(d['state_relative_error']<.01 and
               max(g['relative_square_error'] for g in d['grams'])<.01
               for q in directions for d in q['directions'])
    result=dict(seed=SEED,active_threshold=ACTIVE,scan=counts,finite_differences=directions,
                training_budget=[check_budget(dom) for dom in 'GH'],
                source={k:hashlib.sha256((HERE.parent/'src'/k).read_bytes()).hexdigest()
                  for k in ('tangent.py','reach.py','control.py','arrival.py','policy.py','geometry.py')})
    for row in directions:
        print(row['source'],row['epsilon'],
              [(i['switched_entries'],i['state_relative_error'],
              [g['relative_square_error'] for g in i['grams']]) for i in row['directions']])
    (HERE/'tangent_checks.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
