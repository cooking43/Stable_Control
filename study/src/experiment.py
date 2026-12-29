from policy import *
from concurrent.futures import ProcessPoolExecutor
import time,csv,json,sys
from scipy.signal import periodogram
import arrival as ar
import reach
import tangent as tn
def rms(a):return np.sqrt(np.mean(a*a))
def norm(a):return np.linalg.norm(a,axis=-1)
def evaluate(y,x,s,diag,length=6.):
    t,R=geo.hull(y)
    q,A,Jx=geo.fk(x)
    U=R@A
    cond=np.linalg.cond(Jx)
    vec=np.array([length,0.,0.])
    err=t+(R@(q+A@vec)[...,None])[...,0]-geo.BASE-vec
    tilt=np.rad2deg(np.arccos(np.clip(U[...,2,2],-1,1)))
    yaw=np.rad2deg(np.arctan2(U[...,1,0],U[...,0,0]))
    sl=slice(100,None)
    e=norm(err[sl])*1000
    v=np.diff(err[sl],axis=0)/DT
    a=np.diff(v,axis=0)/DT
    acc=norm(a)
    ref,T,W=geo.references(y,length)
    est=(T@(x-ref)[...,None])[...,0]
    lin=norm(est[sl]-err[sl])*1000
    bound=norm((x-ref)[sl])
    star=(R.swapaxes(1,2)@(geo.BASE-t)[...,None])[...,0]
    J=geo.legs(star[sl],R[sl].swapaxes(1,2),True)[1]
    J[:,:,3:]/=1.15
    sig=np.linalg.svd(J,compute_uv=False)[:,-1]
    rad=.04
    C=np.sqrt(6)*(2/((ref[sl]+geo.ZERO).min(axis=1)-np.sqrt(2)*rad)+1/1.15)
    angle=np.arccos(np.clip((np.trace(U[sl],axis1=1,axis2=2)-1)/2,-1,1))
    certificate=(C*rad<sig)&(bound<=rad*(sig-C*rad/2))&(norm(q[sl]-star[sl])**2+(1.15*angle)**2<=rad**2)
    freq,pow=periodogram(a,fs=20,axis=0)
    e0=norm((t+R@(geo.BASE+vec)-geo.BASE-vec)[sl])*1000
    return dict(pos=rms(e),p95=np.percentile(e,95),pmax=max(e),vel=rms(norm(v)),acc=rms(acc),a95=np.percentile(acc,95),
        amax=max(acc),tilt=rms(tilt[sl]),tmax=max(tilt[sl]),yaw=rms(yaw[sl]),rod=rms(np.diff(x[sl],axis=0)/DT),
        stroke=abs(x).max(),speed=abs(np.diff(x,axis=0)).max()/DT,cmd=abs(s).max(),cspeed=abs(np.diff(s,axis=0)).max()/DT,
        sat=100*diag[sl,0].mean(),clip=100*diag[sl,1].mean(),guard=100*diag[sl,2].mean(),ung=rms(e0),maxcond=max(cond),
        lin=rms(lin),cert=certificate.mean()*100,signorm=sig.min(),a2=rms(norm(np.diff(err[sl][::10],n=2,axis=0)/.25)),
        low=np.sqrt(pow[freq<=1].sum()*20/len(a)),high=np.sqrt(pow[freq>1].sum()*20/len(a)),r_full=rms(norm(err)*1000),
        x=rms(err[sl,0])*1000,y=rms(err[sl,1])*1000,z=rms(err[sl,2])*1000,pose30=100*np.mean((e<30)&(tilt[sl]<.5))),err,tilt
@lru_cache(maxsize=40)
def chosen(domain,tag):
    if tag=='mimo':return tn.predictive_fit(domain),0.,0.
    M=tn.measures(domain)
    if tag=='noAct':M=tn.measures(domain,'unconstr')
    ratio={'position':0.,'loose':.50,'aggressive':.8,'tightPos':.08}.get(tag,.10)
    t,l,budget,_=tn.design_policy(M,ratio,1.e-6,.4,domain,0. if tag=='noTrust' else .1)
    if tag=='diag':
        t[:-1].reshape(4,3,3,-1)[:]*=np.eye(3)[None,:,:,None]
    return t,l,budget
def test(job):
    name,start,sec,seed,scenario,modes,extra=job
    length=extra.get('length',6.)
    interp=extra.get('interp','std')
    domain=extra.get('dom',name[0])
    profile=extra.get('profile','base')
    L,R=limits(scenario)
    ctrl.LIMIT=L;ctrl.RATE=R
    d,b=plant(profile)
    y,m,r,c,z,noise=data(name,start,sec,seed,interp,extra.get('level',1.))
    grams=ar.get(domain)
    prev=ar.pred(m,grams['B'])
    ell,T,W=geo.references(prev,length)
    Tip=T.swapaxes(-1,-2)@T
    Metric=Tip+2.25*W.swapaxes(-1,-2)@W+.08*np.eye(6)
    poles=np.broadcast_to(b,(len(m),6))
    delay=np.broadcast_to(d,(len(m),6))
    def alt(h,di,k,x,p):
        frac=.25+.25*np.sin(.013*k+np.arange(6))
        un=h[np.where(di<4,di,2),np.arange(6)]
        u=h[di-1,np.arange(6)]
        step=p*(1+.18*np.sin(.019*k+np.arange(6)))*((1-frac)*u+frac*un-x)
        return .91*step+.045*(np.roll(step,1)+np.roll(step,-1))
    ret=[]
    for md in modes:
        tag,*sub=md.split(':')
        tic=time.perf_counter()
        fail=0;lam=budget=0.
        if tag.startswith('max_'):
            e=ell.copy()
            v=np.load(OUT/f'per_{domain}_{tag}.npy')
            e[:,1:5]+=tn.change(prev,m,v)
            x,s,diag,box=reach.optimize(d,b,e,T,W,r,noise,scenario,*tn.setup(domain))
            fail=box.fails
        elif tag in ('main','nominal','mimo','position','loose','noGuard','noTrust','noAct','aggressive','diag','long','tightPos'):
            e=ell.copy()
            if tag!='nominal':
                v,lam,budget=chosen(domain,tag)
                tic=time.perf_counter()
                e[:,1:5]+=tn.change(prev,m,v)
            x,s,diag,box=reach.optimize(d,b,e,T,W,r,noise,scenario,*tn.setup(domain),guard=tag!='noGuard')
            fail=box.fails
        elif tag.startswith('R_'):
            _,ratio,reg,pose,*cost=tag.split('_')
            v,lam,budget,_=tn.design_policy(tn.measures(domain,profile,length),float(ratio),float(reg),float(pose),domain,float(cost[0]) if cost else 0.)
            ell1=ell.copy()
            ell1[:,1:5]+=tn.change(prev,m,v)
            x,s,diag,box=reach.optimize(d,b,ell1,T,W,r,noise,scenario,*tn.setup(domain))
            fail=box.fails
        elif tag.startswith(('A_','C_','X_')):
            label,sm,wa,reg,tail=tag.split('_')
            arg=(ell,T,W)
            if label=='A':
                Y=prev.copy()
                Y[:,1:5]=ar.pred(m,ar.weights(grams,2.25,float(sm),float(wa)))
                arg=geo.references(Y,length)
            x,s,diag,box=reach.optimize(d,b,*arg,r,noise,scenario,float(reg),float(tail),.25,True,
                                      sm if label=='X' else 'plain',float(wa))
            fail=box.fails
        elif tag.startswith('D') or tag=='proj':
            if tag=='proj':
                Y=prev[:,1:5]
            else:
                _,o,sm,wa=tag.split('_')
                Y=ar.pred(m,ar.weights(grams,float(o),float(sm),float(wa)))
            target,cross=ar.allocation(Y,d,length)
            x,s,diag=ar.simulate(d,b,target,cross,r,noise,scenario,float(sub[0]) if sub else .25)
        elif tag.startswith('pub_'):
            import published
            x,s,diag=published.run(tag,d,b,r,ell,noise,L,R)
        else:
            rho=float(sub[0]) if sub else .1
            reg=float(sub[1]) if len(sub)>1 else .1
            mode={'prev':'shape3','K2':'known2','K3':'known3','K':'known','world':'world'}.get(tag,tag)
            x,s,diag,box=ctrl.controller(mode,ell,m,r,Metric,rho,delay,poles,noise,alt if scenario=='mismatch' else None,reg,T if tag=='world' else Tip if tag in ('prev','K2','K3') else None)
            diag[:,2]=0
            fail=box.fails
        us=(time.perf_counter()-tic)*1e6/(len(x)-1)
        result,err,tilt=evaluate(y,x,s,diag,length)
        result.update(name=name,start=start,sec=sec,seed=seed,scenario=scenario,mode=md,profile=profile,length=length,interp=interp,
            domain=domain,level=extra.get('level',1.),margin=0.,lam=lam,budget=budget,us=us,fail=fail)
        assert result['speed']<=R/DT+1e-5 and result['stroke']<=L+1e-7 and result['cmd']<=L+1e-6 and result['cspeed']<=R/DT+1e-5
        ret.append(result)
        if md in extra.get('trace',[]):
            dest=OUT/'trace';dest.mkdir(exist_ok=True)
            np.savez_compressed(dest/f"{name}_{start}_{scenario}_{md.replace(':','_')}.npz",y=y,m=m,leg=x,cmd=s,err=err,tilt=tilt,diag=diag,length=length)
    return ret
def run(path,jobs,workers=10):
    rows=[]
    with ProcessPoolExecutor(workers) as p, (OUT/(path+'.csv')).open('w',newline='',encoding='utf8') as f:
        for i,res in enumerate(p.map(test,jobs)):
            if not rows:w=csv.DictWriter(f,fieldnames=res[0]);w.writeheader()
            w.writerows(res);f.flush();rows.extend(res)
            print(path,i+1,len(jobs),flush=True)
    summarize(rows)
def summarize(rows):
    print('mode pos acc p95 tilt sat clip guard us fail')
    for md in dict.fromkeys(r['mode'] for r in rows):
        sel=[r for r in rows if r['mode']==md]
        print(md,*[round(float(np.mean([r[k] for r in sel])),5) for k in 'pos acc p95 tilt sat clip guard us fail'.split()])
if __name__=='__main__':
    if sys.argv[1]=='robval':
        from robust import OPTIONS
        run('robval',[(i,410,65,333+ix,'base',OPTIONS+['mimo','main'],{}) for ix,i in enumerate(['G01','G02','G03','G04','G05','G06','G07','H01','H05','H09','H13','H17','H21'])],13)
    if sys.argv[1]=='fine':
        modes=[f'R_{q}_1e-06_{o}_{cost}' for cost in [.1,.02] for o in [.08,.4,1.] for q in [.055,.10]]
        run('fine',[(i,410,65,333+ix,'base',modes,{}) for ix,i in enumerate(['G01','G02','G03','G04','G05','G06','G07','H01','H05','H09','H13','H17','H21'])],13)
    if sys.argv[1]=='extra':
        modes=['main','nominal','mimo','position','tightPos','X_K2_0.04_0.00015_0','X_K3_0.04_0.00015_0']
        run('extra',[(i,410,65,333+ix,'base',modes,{}) for ix,i in enumerate(['G01','G02','G03','G04','G05','G06','G07','H01','H05','H09','H13','H17','H21'])],13)
    if sys.argv[1]=='trust':
        modes=[f'R_{q}_{reg}_{o}_{cost}' for reg in [1e-6] for cost in [.002,.02,.1] for o in [.25,1.] for q in [.2,.5]]
        run('trust',[(i,410,65,333+ix,'base',modes,{}) for ix,i in enumerate(['G01','G02','G03','G04','G05','G06','G07','H01','H05','H09','H13','H17','H21'])],13)
    if sys.argv[1]=='tval':
        modes=[f'R_{q}_{reg}_{o}' for reg in [1e-6,1e-5] for o in [.25,2.25] for q in [0,.35,.7]]
        run('tval',[(i,410,65,333+ix,'base',modes,{}) for ix,i in enumerate(['G01','G02','G03','G04','G05','G06','G07','H01','H05','H09','H13','H17','H21'])],13)
    if sys.argv[1]=='validate':
        modes=[f'A_0_{a}_{g}_{t}' for a in [0,.085,.22] for g,t in [(.00015,0),(.001,.03),(.003,.1)]]+[f'C_0_0_{g}_{t}' for g,t in [(.00015,0),(.001,.03),(.003,.1),(.0001,1),(.001,1),(.01,1),(.1,1),(1,1)]]+[f'X_{k}_{a}_0.001_1' for k in ['K2','K3','world'] for a in [.03,.15,1]]+['online:0.01','prev:.55:1']
        run('validate',[(i,410,65,333+ix,'base',modes,{}) for ix,i in enumerate(['G01','G02','G03','G04','G05','G06','G07','H01','H05','H09','H13','H17','H21'])],13)
