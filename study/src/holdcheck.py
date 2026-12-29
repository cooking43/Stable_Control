from hold import coefficients,pol,np,OUT
from report import read,write,avg,group,select,axes,finish,slate,teal,orange,blue,violet,navy
import json
def verify():
    rng=np.random.default_rng(654334)
    d,b=pol.plant('base')
    q=(np.arange(10)[:,None]+.5)/10
    w=(1-b)**((9-np.arange(10)[:,None])/10)
    w/=w.sum(0)
    mu=(w*q).sum(0)
    nu=(w*q*(1-q)).sum(0)
    B,C=coefficients('moment',d,b)
    cmds=rng.uniform(-.03,.03,size=(8002,6))
    x0=rng.uniform(-.1,.1,size=(8000,6))
    diff=np.diff(cmds,axis=0)[1:]
    d2=np.diff(cmds,axis=0,n=2)
    def a(s):
        return cmds[2:]+(s-mu)*diff-(1-mu)*((1-s)-(1-mu)*s*(1-s)/nu)*d2
    continuity=abs(a(0)[1:]-a(1)[:-1]).max()
    u=cmds[2:,None]+B*diff[:,None]+C*d2[:,None]
    check=abs(u-np.stack([a(s) for s in q],axis=1)).max()
    v=x0.copy()
    for i in range(10):v+=(1-(1-b)**.1)*(u[:,i]-v)
    endpoint=abs(v-((1-b)*x0+b*cmds[2:])).max()
    assert max(check,endpoint,continuity)<1.e-12
    (OUT/'hold_check.json').write_text(json.dumps(dict(steps=8000,continuity=continuity,grid=check,endpoint=endpoint,
            mu=mu.tolist(),nu=nu.tolist()),indent=2))
def summary():
    R=read('hold_sensitivity')
    assert len(R)==28*12*2
    data=[]
    for dom in 'GH':
        for hz in ['20','200']:
            T=select(R,domain=dom,hz=hz)
            for kind,subset in group(T,'kind').items():
                for mode,r in group(subset,'mode').items():
                    paired=select(subset,mode='mimo')
                    def vals(z,k):return np.array([float(v[k]) for v in sorted(z,key=lambda x:x['name'])])
                    dx=vals(r,'pos')/vals(paired,'pos')-1
                    da=vals(r,'acc')/vals(paired,'acc')-1
                    data.append(dict(domain=dom,hz=hz,kind=kind,mode=mode,
                        **{k:vals(r,k).mean() for k in ['pos','acc','tilt','subclip','p95','a95']},
                        dpos=100*(vals(r,'pos').mean()/vals(paired,'pos').mean()-1),
                        dacc=100*(vals(r,'acc').mean()/vals(paired,'acc').mean()-1),
                        joint=int(((dx<=0)&(da<0)).sum())))
    write('hold_summary',data)
    for r in data:
        if r['hz']=='200':
            print(*[r[k] for k in ['domain','kind','mode']],*[round(r[k],5) for k in ['pos','acc','tilt','dpos','dacc','joint','subclip']])
    fig,M=axes(1,2,3.12);fig.subplots_adjust(wspace=.46)
    raw=read('intersample_summary')
    labels=['阶梯输入','增量限幅','线性连接','中心外推','加权斜坡','连续保矩']
    for j,dom in enumerate('GH'):
        ax=M[0,j]
        R=select(data,domain=dom,hz='200')
        for i,key in enumerate(['base','zoh','line','center','ramp','moment']):
            def val(mode,f):
                if i==0:return float(select(raw,domain=dom,hz='200',mode=mode)[0][f])
                return select(R,kind=key,mode=mode)[0][f]
            x,y=[val('mimo',f) for f in ['pos','acc']]
            a,b=[val('strict',f) for f in ['pos','acc']]
            ax.plot([x,a],[y,b],c=slate,lw=.85)
            ax.plot(x,y,'o',ms=5,mfc='white',mec=blue)
            ax.plot(a,b,'D',ms=4,mfc=teal,mec=teal)
        ax.set_title(['(a) 实船运动','(b) 水池运动'][j])
        ax.set_xlabel('位置 RMS (mm)')
        ax.set_ylabel('加速度 RMS (m/s²)')
        ax.grid(c='#DFEBF1',lw=.5)
    finish(fig,'holds')
if __name__=='__main__':verify();summary()
