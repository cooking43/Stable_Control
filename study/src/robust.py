"""Confirmatory extension. Each calibration run has a separate quadratic accuracy constraint."""
from tangent import *
from scipy.optimize import minimize
from scipy.linalg import solve
import json
def solution(U):
    return np.r_[solve(U[:-1,:-1],-U[:-1,-1],assume_a='pos',check_finite=False),1.]
def cost(U,t):return (U@t)@t
def robust_fit(dom,eta=.15,trust=.1,w=.03,profile='anchor'):
    M=np.array([np.load(OUT/f'tan_{dom}{i}_{profile}_6.npy') for i in sources(dom)])
    P,A,O=M.transpose(1,0,2,3)
    I=np.eye(npar)
    R=np.zeros_like(P[0])
    R[:-1,:-1]=trust*drift(dom)+1e-6*I
    V=(P+R)/P[:,[-1],-1,None]
    V[:,-1,-1]-=1.
    obj=(A/A[:,[-1],-1,None]+w*O/O[:,[-1],-1,None]).mean(0)
    n=len(V)
    def first(z):
        g=z@V.reshape(n,-1)
        t=solution(g.reshape(V.shape[1:]))
        J=cost(V,t)
        return -z@J,-J
    a=minimize(first,np.ones(n)/n,method='SLSQP',jac=True,bounds=[(0.,1.)]*n,options={'ftol':1e-13,'maxiter':200},
                constraints=dict(type='eq',fun=lambda z:z.sum()-1.,jac=lambda z:np.ones_like(z)))
    assert a.success,a
    t0=solution((a.x@V.reshape(n,-1)).reshape(V.shape[1:]))
    m=cost(V,t0).max()
    assert m<0
    ceiling=m*(1-eta)
    def dual(z,return_t=False):
        Q=obj+(z@V.reshape(n,-1)).reshape(obj.shape)
        t=solution(Q)
        J=cost(V,t)
        if return_t:return t
        return -(cost(obj,t)+z@(J-ceiling)),ceiling-J
    b=minimize(dual,a.x+1.,method='L-BFGS-B',jac=True,bounds=[(0.,None)]*n,options={'ftol':1e-15,'gtol':1e-11,'maxiter':500,'maxls':80})
    t=dual(b.x,True)
    if cost(V,t).max()>ceiling:
        alpha=(ceiling-m)/(cost(V,t).max()-m)
        t=alpha*t+(1-alpha)*t0
    assert cost(V,t).max()<ceiling+1e-9
    info=dict(domain=dom,eta=eta,trust=trust,w=w,ceiling=ceiling,m=m,stage1_gap=m+a.fun,stage2_gap=cost(obj,t)+b.fun,
              stage1=a.x.tolist(),stage2=b.x.tolist(),norm=float(np.linalg.norm(t[:-1])),loss=cost(V,t).tolist(),
              pos_pct=(100*(np.sqrt(cost(P,t)/P[:,-1,-1])-1)).tolist(),acc_pct=(100*(np.sqrt(cost(A,t)/A[:,-1,-1])-1)).tolist())
    t[:-1]+=predictive_fit(dom)[:-1]
    return t,info
def key(dom,q):return OUT/f'per_{dom}_{q}'
def train(dom,q):
    eta,trust,w=map(float,q.split('_')[1:])
    t,info=robust_fit(dom,eta,trust,w)
    path=key(dom,q)
    np.save(str(path)+'.npy',t)
    Path(str(path)+'.json').write_text(json.dumps(info,indent=2))
    print(dom,q,round(info['m'],5),np.round(info['acc_pct'],2),info['stage2_gap'],flush=True)
def run_case(pair):train(*pair)
OPTIONS=[f'max_{a}_{s}_{w}' for a in [.1,.4] for s in [.1,.4] for w in [.05,.4]]
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(6) as p:list(p.map(run_case,[(d,q) for d in 'GH' for q in OPTIONS]))
