"""All optimization variables are increments of cylinder position setpoints, in m.
Model mixing is internal to the Hessian and gradient. No output blending."""
DT,H,NC=.05,10,5
import numpy as np
import scipy.sparse as sp
import osqp
V=.90
LIMIT=.60
RATE=V*DT
TAU=.105
NS=4
D=np.arange(1,NS+1)
I=np.eye(6)
J=np.arange(H)[:,None,None]-D[None,:,None]-np.arange(NC)[None,None,:]+1
E=np.maximum(J,0)
A=np.kron(np.tril(np.ones((NC,NC))),I)
DIFF=np.eye(6*NC)-np.eye(6*NC,k=-6)
SMOOTH=DIFF.T@DIFF
IDX=np.triu_indices(NC*6)
# CSC packing of the dense upper triangle for OSQP updates
C,R=np.tril_indices(NC*6)
BOUNDS=sp.csc_matrix(np.vstack([np.eye(NC*6),A]))
def polish(P,g,l,u):
    C=np.vstack([BOUNDS.toarray(),-BOUNDS.toarray()])
    h=np.r_[u,-l]
    z=np.zeros(len(P)); ix=[]
    for _ in range(180):
        W=C[ix]
        H=np.block([[P,W.T],[W,np.zeros((len(ix),len(ix)))]])
        try:d=np.linalg.solve(H,np.r_[-g,h[ix]])
        except np.linalg.LinAlgError:return None
        y=d[:len(z)]
        if (C@y-h).max()<1.e-10:
            if not ix or d[len(z):].min()>-1e-11:return y
            ix.pop(int(d[len(z):].argmin()))
            z=y
        else:
            shift=C@(y-z)
            frac=np.divide(h-C@z,shift,out=np.full_like(h,np.inf),where=shift>1e-12)
            frac[ix]=np.inf
            j=int(frac.argmin())
            z+=max(0.,frac[j])*(y-z)
            ix.append(j)
    return None
class Box:
    def __init__(self):
        self.prob=None
        self.fails=0
        self.solves=0
    def solve(self,P,g,s):
        v=np.linalg.solve(P,-g)
        self.last=v
        if np.max(abs(v))<=RATE and np.max(abs(A@v+np.tile(s,NC)))<=LIMIT:return v[:6]
        self.solves+=1
        cen=np.tile(s,NC)
        l=np.r_[np.full(NC*6,-RATE),-LIMIT-cen]
        u=np.r_[np.full(NC*6,RATE),LIMIT-cen]
        if self.prob is None:
            self.prob=osqp.OSQP()
            tri=sp.csc_matrix((P[R,C],(R,C)),shape=P.shape)
            self.prob.setup(P=tri,q=g,A=BOUNDS,l=l,u=u,verbose=False,eps_abs=1e-12,
                            eps_rel=1e-11,max_iter=15000,check_termination=10)
        else:self.prob.update(Px=P[R,C],q=g,l=l,u=u)
        res=self.prob.solve(raise_error=False)
        if res.info.status_val!=1:
            v=polish(P,g,l,u)
            if v is not None:
                self.last=v
                return v[:6]
            self.fails+=1
            self.last=np.zeros(30)
            return np.zeros(6)
        self.last=res.x
        return res.x[:6]
class Lag:
    # Separate, exponentially discounted fits of the pole for every plausible command age.
    def __init__(self):
        self.xx=np.zeros((NS,6))
        self.xy=np.zeros((NS,6))
        self.yy=np.zeros(6)
    def step(self,hist,old,now):
        # hist[0] is command at k-1; observed increment up to k used here.
        x=hist[D]-old
        y=now-old
        decay=.94
        self.xx=decay*self.xx+x*x
        self.xy=decay*self.xy+x*y
        self.yy=decay*self.yy+y*y
        b0=1-np.exp(-DT/TAU)
        b=np.clip((self.xy+1e-6*b0)/(self.xx+1e-6),.13,.70)
        cost=self.yy-2*b*self.xy+b*b*self.xx
        logits=-(cost-cost.min(axis=0))/(2*(.00034**2))
        e=np.exp(logits)
        return b,e/e.sum(axis=0)
def affine(hist,x,b):
    # h,k=1..H. effect of each move held as an increment.
    G=1-(1-b)[None,:,None,:]**E[...,None]
    z=np.broadcast_to(x,b.shape)
    F=[]
    for h in range(H):
        z=z+b*(hist[np.maximum(D-h-1,0)]-z)
        F.append(z)
    return np.stack(F),G
def quadratic(f,G,w,ref,Q,prev,rho,variance=True):
    # G[h,d,c,i], f[h,d,i]. Q[h,i,j] is the pullback of the tip/angle norm.
    U=np.einsum('hdci,di->hci',G,w)
    v=np.einsum('hdi,di->hi',f,w)-ref
    P=np.einsum('hci,hij,hkj->cikj',U,Q,U).reshape(6*NC,6*NC)
    g=np.einsum('hci,hij,hj->ci',U,Q,v)
    if variance:
        # covariance term, factorized by cylinder; retains all intra-cylinder move correlations
        Z=G-U[:,None,:,:]
        W=w[None,:,:]*Q.diagonal(axis1=1,axis2=2)[:,None,:]
        add=np.einsum('hdci,hdi,hdki->cik',Z,W,Z)
        P.reshape(NC,6,NC,6)[:,np.arange(6),:,np.arange(6)]+=add.transpose(1,0,2)
        g+=np.einsum('hdci,hdi,hdi->ci',Z,W,f-ref[:,None,:]-v[:,None,:])
    P+=rho*SMOOTH
    g[0]-=rho*prev
    return P,g.ravel()
def controller(mode,preview,obs,ref0,Q,rho,delay,poles,noise,plant=None,reg=.1,tip_only=None):
    n=len(obs)
    leg=np.zeros((n,6))
    cmd=leg.copy()
    hist=np.zeros((NS+1,6))
    box=Box()
    estimator=Lag()
    old=np.zeros(6)
    diagnostics=np.zeros((n,3))
    b=np.full((NS,6),1-np.exp(-DT/TAU))
    w=np.eye(NS)[:,[1]]*np.ones(6)
    for k in range(n-1):
        x=leg[k]+noise[k]
        if mode in ('online','map','mean','onlineIK','common','shape','calibrated','shape3'):
            b,w=estimator.step(hist,old,x)
            if mode=='map':w=np.eye(NS)[w.argmax(axis=0)].T
            if mode=='calibrated':w=np.eye(NS)[delay[k]-1].T
            if mode=='common':
                w=np.tile(w.mean(axis=1)[:,None],(1,6))
                b=np.tile(b.mean(axis=1)[:,None],(1,6))
        if mode in ('known','known2','known3','world'):
            b=np.broadcast_to(poles[k],(NS,6))
            w=np.eye(NS)[delay[k]-1].T
        if mode=='off':delta=np.zeros(6)
        elif mode=='now':delta=ref0[k]-hist[0]
        elif mode=='lead':delta=preview[k,3]-hist[0]
        else:
            f,M=affine(hist,x,b)
            if mode=='world':
                P,g=quadratic(f,M,w,preview[k],Q[k],hist[0]-hist[1],reg,False)
                U=np.einsum('hdci,di->hci',M,w)
                v=np.einsum('hdi,di->hi',f,w)-preview[k]
                T=tip_only[k]
                Z=np.diff((T[:,:,None,:]*U[:,None]).reshape(H,3,-1),n=2,axis=0)
                e=np.diff((T@v[:,:,None])[:,:,0],n=2,axis=0)
                P+=rho*Z.reshape(-1,30).T@Z.reshape(-1,30)
                g+=rho*Z.reshape(-1,30).T@e.ravel()
            elif mode in ('shape','shape3','known2','known3'):
                order=2 if mode in ('shape','known2') else 3
                # Regularize bending of the actuator-induced tip trajectory, including
                # already queued moves. The next frames use their own local metric.
                dF=np.diff(np.concatenate((np.broadcast_to(x,(1,NS,6)),f)),n=order,axis=0)
                dG=np.diff(np.concatenate((np.zeros_like(M[:1]),M)),n=order,axis=0)
                f=np.concatenate((f,dF))
                M=np.concatenate((M,dG))
                penalty=Q[k] if tip_only is None else tip_only[k]
                W=np.concatenate((Q[k],rho*penalty[order-1:]))
                ref=np.concatenate((preview[k],np.zeros((len(dF),6))))
                P,g=quadratic(f,M,w,ref,W,hist[0]-hist[1],reg,True)
            else:
                P,g=quadratic(f,M,w,preview[k],Q[k],hist[0]-hist[1],rho,mode not in ('mean','map','known','fixed','IK','blind','calibrated'))
            delta=box.solve(P,g,hist[0])
        old=x
        cmd[k]=np.clip(hist[0]+np.clip(delta,-RATE,RATE),-LIMIT,LIMIT)
        demanded=poles[k]*(hist[delay[k]-1,np.arange(6)]-leg[k])
        if plant is not None:
            demanded=plant(hist,delay[k],k,leg[k],poles[k])
        leg[k+1]=np.clip(leg[k]+np.clip(demanded,-RATE,RATE),-LIMIT,LIMIT)
        diagnostics[k]=np.mean(abs(demanded)>RATE+1e-10),np.mean(abs(delta)>RATE+1e-6),np.mean(abs((w*D[:,None]).sum(axis=0)-delay[k]))
        hist[1:]=hist[:-1]
        hist[0]=cmd[k]
    cmd[-1]=cmd[-2]
    return leg,cmd,diagnostics,box

