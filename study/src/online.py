"""Single-sample implementation for the nominal research model, SI units.

Call .step(measured_hull, measured_extension) once per sample. Returns an
absolute setpoint in leg extensions relative to home. No motion file input.
"""
from policy import *
from arrival import jac,metric,UNITS,TAPS
from tangent import edges, setup
from reach import maps

class Gangway:
    def __init__(self,domain='G',version='strict',model_path=None):
        self.d,self.b=plant('base')
        self.F,self.G=maps(self.d,self.b)
        self.reg,tail=setup(domain)
        self.omega=np.r_[np.ones(5),np.full(5,tail)]
        self.obs=np.zeros(6)
        self.queue=np.zeros((4,6))
        self.box=ctrl.Box()
        self.hull_history=None
        self.ref_history=None
        self.L,self.R=limits('base')
        assert ctrl.RATE==self.R and ctrl.LIMIT==self.L,'Require nominal limits, no parallel pressure cases in this process.'
        with np.load(model_path or (ROOT/'models'/f'{domain}.npz')) as model:
            self.B=model['B']
            self.coef=model[version].reshape(4,3,48)
        self.domain=domain
    def step(self,measured_hull,measured_extension):
        y=np.asarray(measured_hull,dtype=float)
        x=np.asarray(measured_extension,dtype=float)
        if y.shape!=(3,) or x.shape!=(6,) or not np.all(np.isfinite(np.r_[x,y])):
            raise ValueError('Need three finite motion and six finite leg coordinates')
        if self.hull_history is None:self.hull_history=np.tile(y,(48,1))
        diff=(self.hull_history-y)*UNITS
        prev=y+np.einsum('ji,jih->hj',diff.T,self.B)/UNITS
        self.hull_history[1:]=self.hull_history[:-1]
        self.hull_history[0]=y
        feat=(np.add.reduceat(diff.T,edges[:-1],axis=-1)/np.diff(edges)).ravel()
        ref,T,W=geo.references(np.vstack((y,prev)),6.)
        r=np.clip(ref[0],-self.L,self.L)
        ell=ref[1:].copy()
        ell[1:5]+=(jac(prev[1:5])@((self.coef@feat)/UNITS)[...,None])[...,0]
        if self.ref_history is None:self.ref_history=np.tile(r,(48,1))
        self.ref_history[1:]=self.ref_history[:-1]
        self.ref_history[0]=r
        rad=max(.975*abs(self.queue[0]-r).max(),2*abs(self.ref_history-r).max())
        xh=.25*x+.75*self.obs
        h=np.vstack((xh,self.queue))
        Q=metric(T[1:],W[1:])*self.omega[:,None,None]
        M=(Q@self.G).reshape(-1,30)
        P=M.T@self.G.reshape(-1,30)+self.reg*ctrl.SMOOTH
        g=M.T@(self.F@h.ravel()-ell).ravel()
        g[:6]-=self.reg*(h[1]-h[2])
        a=self.box.solve(P,g,h[1])
        c=np.clip(np.clip(h[1]+np.clip(a,-self.R,self.R),-self.L,self.L),r-rad,r+rad)
        actual=h[self.d,np.arange(6)]
        self.obs=np.clip(xh+np.clip(self.b*(actual-xh),-self.R,self.R),-self.L,self.L)
        self.queue[1:]=self.queue[:-1]
        self.queue[0]=c
        return c
def export():
    from experiment import chosen
    from arrival import get
    from extension import strict
    dest=ROOT/'models'
    dest.mkdir(exist_ok=True)
    for dom in 'GH':
        np.savez_compressed(dest/f'{dom}.npz',B=get(dom)['B'],nominal=np.zeros(576),
            main=chosen(dom,'main')[0][:-1],mimo=chosen(dom,'mimo')[0][:-1],
            strict=np.load(OUT/f'per_{dom}_{strict[dom]}.npy')[:-1])
def verify():
    import time, csv
    from arrival import pred
    from tangent import change
    from reach import optimize
    rows=[]
    for name in ['G01','H09']:
        y,m,r,_,_,noise=data(name,70,45,3170+int(name[1:]))
        for tag in ['mimo','main','strict']:
            obj=Gangway(name[0],tag)
            prev=pred(m,obj.B)
            l,T,W=geo.references(prev,6.)
            l[:,1:5]+=change(prev,m,np.r_[obj.coef.ravel(),1.])
            x,s,diag,box=optimize(obj.d,obj.b,l,T,W,r,noise,'base',*setup(name[0]))
            # Compare both closed loops, including their separately updated states.
            a=np.zeros_like(x);c=np.zeros_like(s);t=[]
            for k in range(len(m)-1):
                start=time.perf_counter()
                c[k]=obj.step(m[k],a[k]+noise[k])
                t.append((time.perf_counter()-start)*1000)
                e=c[k-obj.d,np.arange(6)]
                a[k+1]=np.clip(a[k]+np.clip(obj.b*(e-a[k]),-obj.R,obj.R),-obj.L,obj.L)
            dx=abs(a-x).max();dc=abs(c[:-1]-s[:-1]).max()
            row=dict(name=name,mode=tag,steps=len(t),x_max_m=dx,c_max_m=dc,
                p50_ms=np.median(t),p95_ms=np.percentile(t,95),p99_ms=np.percentile(t,99),
                max_ms=max(t),failed=obj.box.fails)
            print(row,flush=True);rows.append(row)
            assert obj.box.fails==0 and max(dx,dc)<1e-6
    with (OUT/'online_check.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':
    import sys
    if 'export' in sys.argv:export()
    verify()
