"""Separate 20 Hz acceleration loss ablation. Keep the 200 Hz position and angle Grams.
Use a forward KKT solve for state and uncompressed output perturbations.
"""
from micro import *
from extension import strict
from formal import G,H
import csv
def train(arg):
    dom,i=arg
    fine,y,m,r,noise,d,b,prev,v,ell,T,W=load_segment(f'{dom}{i:02}',70,210,3170+i,210)
    reg,tail=setting(dom)
    ell[:,1:5]+=change(prev,m,v)
    D=jac(prev[:,1:5])/UNITS
    feat=feature(m)
    F,_=lifted.lift(d,True)
    F=F.reshape(60,42)
    I=np.eye(30)
    K=np.eye(6)
    M=np.zeros((7,6,npar))
    est=np.zeros((6,npar))
    Jx=np.zeros((len(y)-1,6,npar))
    L,R=limits('base')
    ia=np.arange(6)
    def tape(k,P,B,h,v0,guard,prior):
        nonlocal est
        Jx[k]=M[0]
        ix=np.flatnonzero(abs(v0)>=R-1e-9)
        jx=np.flatnonzero(abs(ctrl.A@v0+np.tile(h[2],5))>=L-1e-9)
        C=np.vstack((I[ix],ctrl.A[jx]))
        rhs=np.zeros((30+len(C),54))
        rhs[:30,:42]=-B.T@F
        rhs[:6,12:18]+=reg*K
        rhs[:6,18:24]-=reg*K
        for p in range(4):rhs[:30,42+3*p:45+3*p]=B[6+p*6:12+p*6].T@D[k,p]
        if len(jx):rhs[30+len(ix):,12:18]=-K[jx%6]
        lhs=np.block([[P,C.T],[C,np.zeros((len(C),len(C)))]]) if len(C) else P
        try:S=np.linalg.solve(lhs,rhs)[:6]
        except np.linalg.LinAlgError:S=(np.linalg.pinv(lhs)@rhs)[:6]
        M[0]=.25*M[0]+.75*est
        U=M[2]+S[:,:42]@M.reshape(42,npar)+np.kron(S[:,42:],feat[k])
        hit=abs(guard)>1e-10
        if np.any(hit):
            center=np.clip(r[k],-L,L)
            j=np.argmax(abs(h[2]-center))
            rad=2*abs(np.clip(r[max(0,k-47):k+1],-L,L)-center).max()
            dr=.975*np.sign(h[2,j]-center[j])*M[2,j] if .975*abs(h[2,j]-center[j])>rad else 0.
            U[hit]=-np.sign(guard[hit,None])*dr
        est=F[:6]@M.reshape(42,npar)
        est[abs(prior)>=L]=0.
        M[0]=Jx[k]
        M[0]=F[:6]@M.reshape(42,npar)
        low,up=M[d+2,ia],M[d+1,ia]
        for alpha in (np.arange(10)+.5)/10:
            M[1]=LAG1*M[1]+(1-LAG1)*((1-alpha)*low+alpha*up)
        M[3:]=M[2:6];M[2]=U
    X,diff,peak=lifted.run(y,m,r,noise,d,b,reg,tail,ell,T,W,True,tape)
    E,tilt,_=actual_metrics(fine,X)
    sl=slice(1000,None,10)
    q,A,J=geo.fk(X[sl])
    _,U=geo.hull(fine[sl])
    H0=np.linalg.inv(J)
    T0=U@H0[:,:3]-geo.skew((U@A)@np.array([6.,0,0]))@(U@H0[:,3:])
    Jtip=np.concatenate((T0@Jx[100:],E[sl,:,None]),axis=2)
    C=np.diff(Jtip,n=2,axis=0).reshape(-1,npar+1)
    grams=np.load(OUT/f'tan_{dom}{i}_micro_6.npy')
    low=C.T@C/len(Jtip)
    rest=grams[1]-low
    # Difference between the fine and pooled Grams should be PSD up to rounding.
    emin=np.linalg.eigvalsh(rest)[0]
    assert emin>-1e-10
    share=rest[-1,-1]/grams[1,-1,-1]
    print(dom,i,'unseen share',share,'lambda_min',emin,flush=True)
    grams[1]=low
    np.save(OUT/f'tan_{dom}{i}_coarse_6.npy',grams)
    return dict(dom=dom,record=i,unseen_share=share,smallest_eigenvalue=emin)
def test(arg):
    name,start,seed=arg
    dom=name[0]
    fine,y,m,r,noise,d,b,prev,v,ell,T,W=load_segment(name,start,65,seed,125)
    rows=[]
    for mode in ['coarse','micro','mimo']:
        ref=ell.copy()
        ref[:,1:5]+=change(prev,m,v if mode=='mimo' else np.load(OUT/f'{mode}_{dom}.npy'))
        X,diff,peak=lifted.run(y,m,r,noise,d,b,*setting(dom),ref,T,W,True)
        E,tilt,_=actual_metrics(fine,X)
        A=np.diff(E[1000:],n=2,axis=0)*200**2
        B=np.diff(E[1000::10],n=2,axis=0)*20**2
        coarse=10*(B*B).sum()
        total=(A*A).sum()
        assert total>=coarse
        rows.append(dict(name=name,domain=dom,mode=mode,start=start,seed=seed,discrepancy=diff,subpeak=peak,
             acc20=np.sqrt(coarse/len(A)),remainder=np.sqrt((total-coarse)/len(A)),share=1-coarse/total,**scores(E,tilt,X,200)))
    return rows
def save(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':
    import sys
    if 'test' not in sys.argv:
        with ProcessPoolExecutor(6) as ex:
            rows=list(ex.map(train,[(dom,i) for dom in 'GH' for i in sources(dom)]))
        save('coarse_check',rows)
        for dom in 'GH':
            eta,trust,w=map(float,strict[dom].split('_')[1:])
            v,info=robust.robust_fit(dom,eta,trust,w,'coarse')
            np.save(OUT/f'coarse_{dom}.npy',v)
            (OUT/f'coarse_{dom}.json').write_text(json.dumps(info,indent=2))
    with ProcessPoolExecutor(10) as ex:
        rows=[r for block in ex.map(test,[(k,start,12131+i+offset) for start,offset in [(500,0),(675,200)] for i,k in enumerate(G+H)]) for r in block]
    save('coarse_loss',rows)
    for dom in 'GH':
        for mode in ['coarse','micro','mimo']:
            sub=[r for r in rows if r['domain']==dom and r['mode']==mode]
            print(dom,mode,*[np.mean([r[f] for r in sub]) for f in 'pos acc acc20 remainder share tilt'.split()],flush=True)
