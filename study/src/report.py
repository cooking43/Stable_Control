from drawing import *
import csv,json
from matplotlib.colors import LinearSegmentedColormap
out=root/'result'
def read(file):
    return list(csv.DictReader((out/(file+'.csv')).open(encoding='utf8')))
def write(file,rows):
    with (out/(file+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        c=csv.DictWriter(f,fieldnames=rows[0])
        c.writeheader();c.writerows(rows)
def select(R,**kw):
    return [r for r in R if all(r[k]==v for k,v in kw.items())]
fields='pos acc p95 pmax a95 amax vel tilt yaw tmax pose30 lin cert low high a2 x y z r_full rod guard clip sat maxcond ung'.split()
def avg(R,mode,field):
    a=[float(r[field]) for r in R if r['mode']==mode]
    if not a:raise ValueError((mode,field))
    return float(np.mean(a))
def group(R,key):
    return {v:select(R,**{key:v}) for v in sorted({r[key] for r in R})}
def delta(R,f,tag='mimo'):return 100*(avg(R,'main',f)/avg(R,tag,f)-1) if avg(R,tag,f) else None
def summary(R):
    return [dict(group=dom,mode=tag,n=len(rr),**{f:avg(rr,tag,f) for f in fields},fails=sum(int(r['fail']) for r in rr)) for dom,z in group(R,'domain').items() for tag,rr in group(z,'mode').items()]
def mainstats():
    C=read('compare');B=read('repeat')
    R=[r for r in C+B if r['mode'] in ['main','mimo','nominal']]
    assert len(C)==28*11 and len(B)==56*3 and len(R)==252
    write('all_main',summary(R));write('all_compare',summary(C))
    pairs=[]
    for name,z in group(R,'name').items():
        assert len(z)==9
        assert len({(r['seed'],r['mode']) for r in z})==9
        pairs.append(dict(name=name,**{m+'_'+f:avg(z,m,f) for m in ['mimo','main'] for f in fields},
            **{f+'_pct':delta(z,f) for f in fields}))
    write('pairs',pairs)
    rng=np.random.default_rng(51702)
    rows=[]
    for dom,z in group(R,'domain').items():
        P=[p for p in pairs if p['name'][0]==dom];N=len(P)
        boot=rng.integers(N,size=(20000,N))
        for f in fields:
            a,b=np.array([[p['main_'+f],p['mimo_'+f]] for p in P]).T
            if (b==0).any():continue
            D=100*(a[boot].mean(axis=1)/b[boot].mean(axis=1)-1)
            rows.append(dict(group=dom,metric=f,main=a.mean(),mimo=b.mean(),pct=delta(z,f),lo=np.percentile(D,2.5),hi=np.percentile(D,97.5),
                wins=int((a<=b).sum()),both=sum(p['pos_pct']<=0 and p['acc_pct']<0 for p in P),worst=P[np.argmax(a/b)]['name'],worst_pct=100*((a/b).max()-1)))
    write('paired_summary',rows)
    for p in rows:
        if p['metric'] in ['pos','acc','p95','tilt','a2','low','high','cert','r_full']:
            print(p['group'],p['metric'],*(round(float(p[k]),5) for k in ['main','mimo','pct','lo','hi','wins','both']),p['worst'],round(p['worst_pct'],2))
    return C,R,pairs
def stressstats():
    R=read('stress')
    for r in R:
        key=r['scenario']
        if r['profile']!='base':key=r['profile']
        if r['length']!='6.0':key='long'
        if r['level']!='1.0':key='clean' if r['level']=='0.0' else 'noise'
        if r['interp']!='std':key='raw'
        r['test']=key
    rows=[]
    for key,z in group(R,'test').items():
        for dom,u in group(z,'domain').items():
            rows.append(dict(test=key,domain=dom,n=len(u)//3,**{m+'_'+f:avg(u,m,f) for m in ['main','mimo','nominal'] for f in ['pos','acc','tilt']},
                    **{f:delta(u,f) for f in ['pos','acc','tilt','p95']},fails=sum(int(r['fail']) for r in u)))
    if len(rows)==18 and len(R)==351:write('stress_pairs',rows)
    return rows
def axes(r,c,h,**kwargs):
    fig,arr=plt.subplots(r,c,figsize=(8.25,h),squeeze=False,**kwargs)
    return fig,arr
def heat(ax,A,rlabels,clabels,title,fmt=None,highlight='min'):
    cmap=LinearSegmentedColormap.from_list("Ocean",['#F3F6FA','#B7DEE7','#5EAEBB','#005462'])
    mn=A.min(1);mx=A.max(1)
    v=1-(A-mn[:,None])/(mx-mn+1e-12)[:,None]
    ax.imshow(v,cmap=cmap,aspect='auto',vmin=0,vmax=1)
    ax.set_xticks(range(len(clabels)),clabels);ax.xaxis.tick_top()
    ax.set_yticks(range(len(rlabels)),rlabels)
    ax.tick_params(length=0,pad=5,labelsize=8.8)
    ax.set_xticks(np.arange(-.5,len(clabels),1),minor=True)
    ax.set_yticks(np.arange(-.5,len(rlabels),1),minor=True)
    ax.tick_params(which='minor',length=0)
    ax.grid(which='minor',color='white',lw=1)
    for s in ax.spines.values():s.set_visible(False)
    for i,row in enumerate(A):
        for j,x in enumerate(row):
            txt(ax,j,i,format(x,fmt[i] if fmt else '.3f'),'white' if v[i,j]>.78 else navy,8.6,v[i,j]>.99999)
    ax.set_title(title,pad=9)
def plot_all(C,R,pairs):
    fig,M=axes(1,2,2.92)
    fig.subplots_adjust(wspace=.45)
    for j,dom in enumerate('GH'):
        z=select(R,domain=dom)
        keys=['pos','p95','acc','a95','vel','tilt','yaw','rod']
        x=np.array([[avg(z,t,f) for t in ['nominal','mimo','main']] for f in keys])
        heat(M[0,j],x,['位置 RMS (mm)','位置 P95 (mm)','加速度 RMS (m/s²)','加速度 P95 (m/s²)','端速 RMS (m/s)','倾角 RMS (°)','艏角 RMS (°)','杆速 RMS (m/s)'],
             ['分轴预报','多变量预报','本文'],['(a) 实船运动回放','(b) 水池运动回放'][j],['.3f']*4+['.4f']*4)
    finish(fig,'metrics')
    fig,M=axes(1,2,3.05);fig.subplots_adjust(wspace=.34)
    for j,dom in enumerate('GH'):
        ax=M[0,j]
        P=[p for p in pairs if p['name'][0]==dom]
        x=np.array([p['pos_pct'] for p in P]);y=np.array([p['acc_pct'] for p in P])
        ax.axvline(0,color=slate,lw=.8)
        good=(x<=0)&(y<0)
        for ix,c,mark in [(good,teal,'D'),(~good,orange,'o')]:
            ax.scatter(x[ix],y[ix],s=30,marker=mark,c=c,edgecolors='white',lw=.55,zorder=3)
        ax.set_xlim(x.min()-(.04 if not j else .6),x.max()+(.06 if not j else .7))
        ax.set_ylim(y.min()-(.08 if not j else .6),y.max()+(.07 if not j else .6))
        ax.set_axisbelow(True);ax.grid(c='#DFEBF1',lw=.5)
        for i in set([np.argmax(x),np.argmin(x),np.argmax(y)]):
            ax.annotate(P[i]['name'],(x[i],y[i]),xytext=(-6 if x[i]==x.max() else 5,7),textcoords='offset points',ha='right' if x[i]==x.max() else 'left',fontsize=8)
        ax.set_title(['(a) 七个实船浪向','(b) 二十一组水池工况'][j])
        ax.set_xlabel('位置 RMS 变化 (%)')
        ax.set_ylabel('加速度 RMS 变化 (%)')
    finish(fig,'pairs')
    fig,M=axes(1,2,3.15);fig.subplots_adjust(wspace=.32)
    tags=['nominal','C_0_0_0.001_1','X_K2_0.15_0.001_1','X_K3_0.15_0.001_1','X_world_0.15_0.001_1','online:0.01','prev:.55:1','mimo','main']
    for j,dom in enumerate('GH'):
        ax=M[0,j];z=select(C,domain=dom)
        shifts=[[(10,0),(10,-7),(10,-8),(8,-5),(9,4),(9,2),(-5,7),(12,0),(10,-10)],
                [(-8,5),(-6,-12),(7,-10),(6,-4),(5,2),(7,3),(-7,7),(-5,7),(-5,-9)]][j]
        for k,(tag,label) in enumerate(zip(tags,['分轴','全时域','二阶','三阶','世界系','在线','前版','多变量','本文'])):
            x,y=[avg(z,tag,f) for f in ['pos','acc']]
            c=teal if tag=='main' else blue if tag=='mimo' else violet if tag.startswith('X') else slate
            ax.scatter(x,y,color=c,s=35 if k>=7 else 23,marker='D' if k==8 else 'o',zorder=3,edgecolors='white',linewidths=.5)
            ax.annotate(label,(x,y),xytext=shifts[k],textcoords='offset points',color=c,fontsize=8.1,ha='left' if shifts[k][0]>0 else 'right')
        ax.set_xlabel('位置 RMS (mm)');ax.set_ylabel('加速度 RMS (m/s²)')
        ax.set_title(['(a) 实船运动 · 主时段','(b) 水池运动 · 主时段'][j]);ax.grid(c='#DDE8ED',lw=.5);ax.margins(x=.19,y=.15)
    finish(fig,'trade')
    fig,axes2=axes(3,2,4.35);fig.subplots_adjust(hspace=.38,wspace=.29)
    for j,name in enumerate(['G01','H01']):
        for tag,color,ls in [('mimo',blue,'-'),('main',teal,'-')]:
            with np.load(out/'trace'/f'{name}_500_base_{tag}.npz') as U:
                e=U['err'][100:]
                a=np.diff(e,axis=0,n=2)*400
                t=np.arange(len(e))*.05
                if tag=='main':axes2[0,j].plot(t[:240],U['y'][100:340,0],c=slate,lw=1.1)
                axes2[1,j].plot(t[:240],e[:240,2]*1000,c=color,lw=1,ls=ls,alpha=.95)
                f=np.fft.rfftfreq(len(a),.05);v=abs(np.fft.rfft(a,axis=0))**2
                v[0]=0
                cum=np.cumsum(v.sum(axis=1)*np.r_[1,np.full(len(f)-2,2),1])/len(a)**2
                axes2[2,j].plot(f,np.sqrt(cum),color=color,lw=1.3,label='多变量预报' if tag=='mimo' else '本文')
        axes2[0,j].set_title(['(a) G01','(b) H01'][j])
        for i,ylabel in enumerate(['升沉 (m)','竖向误差 (mm)','累计 RMS (m/s²)']):
            ax=axes2[i,j]
            ax.grid(color='#E3EBF1',lw=.5);ax.set_ylabel(ylabel,fontsize=8.5)
            ax.tick_params(labelsize=8)
            if i<2:ax.set_xlim(0,12)
            else:ax.set_xlim(0,10);ax.set_xlabel('频率上限 (Hz)')
        axes2[2,j].legend(frameon=False,loc='lower right',fontsize=8)
    finish(fig,'trace')
if __name__=='__main__':
    C,R,pairs=mainstats()
    plot_all(C,R,pairs)
    if (out/'ablate.csv').exists():write('ablate_summary',summary(read('ablate')))
    if (out/'stress.csv').exists():stressstats()
