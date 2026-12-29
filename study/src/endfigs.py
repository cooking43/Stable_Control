"""Plot the actual sample grid, sensitivity of the hold, and per-record confirmation."""
from report import *
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
def two_clocks():
    from micro import load_segment,setting,change,OUT,lifted,actual_metrics
    fig,ax=plt.subplots(1,2,figsize=(8.45,2.43),gridspec_kw=dict(width_ratios=[1.,1.18]))
    fig.subplots_adjust(wspace=.33)
    h=ax[0]
    t=np.arange(30)*5
    sequence=np.array([0,25,-12,12])
    a=(np.arange(10)+.5)/10
    line=(sequence[:-1,None]*(1-a)+sequence[1:,None]*a).ravel()
    h.stairs(sequence[1:],[0,50,100,150],baseline=None,lw=1.35,color=blue,label='整拍保持')
    h.stairs(line,np.r_[t,150],baseline=None,lw=1.5,color=teal,label='子步过渡')
    h.scatter(t+2.5,line,c=teal,s=6)
    h.set(xlim=(0,150),ylim=(-18,40),xticks=[0,50,100,150],xlabel='已到达命令的作用时间 (ms)',ylabel='单杆参考 (mm)')
    h.legend(ncol=2,loc='upper center',fontsize=8,frameon=False,handlelength=1.4)
    h.set_title('(a) 已到达的两条命令 · 示意')
    fine,y,m,r,noise,d,b,prev,v,ell,T,W=load_segment('G01',500,65,12131,125)
    h=ax[1]
    for tag,c,lab in [('mimo',blue,'MIMO'),('micro',teal,'子步校准')]:
        ref=ell.copy()
        ref[:,1:5]+=change(prev,m,v if tag=='mimo' else np.load(OUT/'micro_G.npy'))
        X,diff,peak=lifted.run(y,m,r,noise,d,b,*setting('G'),ref,T,W,True)
        err,tilt,residual=actual_metrics(fine,X)
        e=err[1000:,2]
        acc=np.diff(e,n=2)*200**2
        h.plot(np.arange(1,202)/200,acc[:201],color=c,lw=1.05,label=lab)
        if tag=='micro':
            coarse=np.diff(e[::10],n=2)*20**2
            h.scatter(np.arange(1,21)/20,coarse[:20],facecolor='white',edgecolor=orange,lw=.85,zorder=6,s=12,label='每十点差分')
    h.set(xlim=(0,1),xlabel='评分起点后时间 (s)',ylabel='竖向加速度 (m/s²)')
    lo,hi=h.get_ylim();h.set_ylim(lo,hi+.26*(hi-lo))
    h.set_title('(b) G01 · 首秒竖向响应')
    h.legend(ncol=3,loc='upper center',fontsize=7.5,frameon=False,handlelength=1.2,columnspacing=1.2,handletextpad=.5)
    for h in ax:
        h.grid(c='#DFEBF1',lw=.5);h.set_axisbelow(True)
    finish(fig,'microtime')
def pairs():
    R=read('confirm_pairs')
    fig,M=axes(1,2,2.45)
    fig.subplots_adjust(wspace=.29)
    for j,dom in enumerate('GH'):
        h=M[0,j]
        z=select(R,mode='micro',domain=dom,scale='1.0')
        x,y=np.array([[float(r['pos_pct']),float(r['acc_pct'])] for r in z]).T
        h.axvline(0,color=slate,ls='--',lw=.85)
        h.scatter(x[x<=0],y[x<=0],marker='D',facecolor=teal,edgecolor='white',lw=.45,s=27,zorder=5)
        h.scatter(x[x>0],y[x>0],marker='o',facecolor=orange,edgecolor='white',lw=.45,s=27,zorder=5)
        h.set_xlabel('位置 RMS 变化 (%)');h.set_ylabel('加速度 RMS 变化 (%)')
        h.set_title(['(a) 实船运动 · 6 条','(b) 水池运动 · 21 条'][j])
        h.margins(.11,.2)
        lo,hi=h.get_xlim()
        h.set_xlim(lo,max(.2,hi+.05*(hi-lo)))
        for k,r in enumerate(z):
            if x[k]>0:
                dx,dy={'H09':(-7,-12),'H21':(-5,6),'H18':(-6,-6)}[r['name']]
                h.annotate(r['name'],(x[k],y[k]),xytext=(dx,dy),textcoords='offset points',ha='right',fontsize=8,color=orange)
        h.grid(c='#DFEBF1',lw=.5);h.set_axisbelow(True)
    finish(fig,'confpairs')
def frontier():
    R=list(csv.DictReader((out/'dense_match.csv').open(encoding='utf-8-sig')))
    assert len(R)==1008
    fig,M=axes(1,2,2.6);fig.subplots_adjust(wspace=.32)
    for j,dom in enumerate('GH'):
        h=M[0,j];z=select(R,domain=dom)
        for tag,c,m,lab in [('mimo',blue,'o','MIMO'),('micro',teal,'D','子步校准')]:
            pts=sorted((float(g),avg(q,tag,'pos'),avg(q,tag,'acc')) for g,q in group(z,'reg').items())
            g,x,y=np.array(pts).T
            p=np.where(g==[.001,.004][j])[0][0]
            if tag=='mimo':
                h.axvline(x[p],ls='--',lw=.85,c=slate)
            h.plot(x,y,color=c,lw=1.25,marker=m,ms=4,mfc='white',label=lab)
            h.plot(x[p],y[p],marker=m,color=c,ms=5.4,ls='none')
        h.legend(loc='upper right',fontsize=8,frameon=False)
        h.grid(c='#DFEBF1',lw=.5);h.set_axisbelow(True)
        h.set_xlabel('位置 RMS (mm)');h.set_ylabel('加速度 RMS (m/s²)')
        h.set_title(['(a) 实船运动 · 9 档权重','(b) 水池运动 · 9 档权重'][j])
        h.xaxis.set_major_locator(MaxNLocator(nbins=5))
    finish(fig,'frontier')
def diagnostic():
    R=read('coarse_loss')
    N=read('micro_noise')
    fig,M=axes(1,2,2.65);fig.subplots_adjust(wspace=.32)
    h,v=M[0]
    for j,(dom,lab,c,marker) in enumerate([('G','实船',blue,'o'),('H','水池',teal,'D')]):
        z=select(R,domain=dom)
        key=['acc20','remainder','acc']
        change=np.array([100*(avg(z,'micro',f)/avg(z,'coarse',f)-1) for f in key])
        x=np.arange(3)+(j-.5)*.34
        h.bar(x,change,.31,color=c,label=lab,zorder=3)
        for X,Y in zip(x,change):
            h.text(X,Y+(-.16 if Y>0 else .16),f'{Y:+.2f}',ha='center',va='bottom' if Y<0 else 'top',color='white',fontsize=7,zorder=6)
        a=select(N,domain=dom,interp='std')
        data=sorted((float(level),100*(avg(t,'micro','acc')/avg(t,'mimo','acc')-1)) for level,t in group(a,'level').items())
        v.plot(*zip(*data),lw=1.4,c=c,marker=marker,label=lab,ms=5)
    h.set_xticks([0,1,2],['粗网格','余项','全频'])
    h.set_ylim(-4.4,2.)
    h.set_ylabel('相对仅用粗网格的变化 (%)')
    h.set_title('(a) 加速度 RMS 的分量')
    h.legend(loc='lower left',ncol=2,frameon=False,fontsize=8)
    v.set_title('(b) 观测噪声敏感性')
    v.set_xticks([0,.5,1,2])
    v.set_xlabel('观测噪声标准差倍率')
    v.set_ylabel('相对 MIMO 的加速度变化 (%)')
    v.legend(loc='lower left',frameon=False,fontsize=8)
    for a in [h,v]:
        a.grid(c='#DFEBF1',axis='y',lw=.5)
        a.set_axisbelow(True)
        a.axhline(0,lw=.8,c=slate)
    finish(fig,'diagnose')
if __name__=='__main__':
    import sys
    two_clocks();pairs()
    if 'quick' not in sys.argv:frontier();diagnostic()
