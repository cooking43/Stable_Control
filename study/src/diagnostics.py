from report import *
def diagfig():
    fig,ax=axes(1,2,3.32)
    fig.subplots_adjust(wspace=.28)
    rowlabels=['多变量预报','只求位置与姿态','删除跨通道系数','忽略活动约束','去修正能量项','去收缩保护','放宽预算','本文']
    tags=['mimo','position','diag','noAct','noTrust','noGuard','loose','main']
    z=read('ablate')
    for j,dom in enumerate('GH'):
        Z=select(z,domain=dom)
        A=np.array([[avg(Z,t,f) for t in tags] for f in ['pos','acc','tilt']])
        ax0=ax[0,j]
        v=np.array([np.argsort(np.argsort(x)) for x in A],dtype=float)
        cmap=LinearSegmentedColormap.from_list("tones",['#005462','#77B9C9','#D3EBF0','#F2F6F9'])
        ax0.imshow(v.T,cmap=cmap,aspect='auto',vmin=0,vmax=len(tags)-1)
        ax0.set_xticks(np.arange(3),['位置 (mm)','加速度 (m/s²)','倾角 (°)']);ax0.xaxis.tick_top()
        ax0.set_yticks(range(len(tags)),rowlabels if j==0 else [])
        for h in range(3):
            for i in range(len(tags)):txt(ax0,h,i,format(A[h,i],'.3f' if h<2 else '.4f'),'white' if v[h,i]<=1 else navy,9,i==7)
        ax0.tick_params(length=0,pad=5,labelsize=8.5)
        for s in ax0.spines.values():s.set_visible(False)
        for h in np.arange(.5,len(tags)-1):ax0.axhline(h,c='white' if h<6 else navy,lw=1.)
        for i in [.5,1.5]:ax0.axvline(i,c='white',lw=1.)
        ax0.set_title(['(a) 实船运动','(b) 水池运动'][j])
    finish(fig,'ablation')
    fig,ax=axes(1,2,3.4);fig.subplots_adjust(wspace=.18)
    Z=stressstats()
    labels=['收窄行程与限速','扩大行程与限速','反向排列','同步执行','分数时延与耦合','不加量测噪声','量测噪声翻倍','替代基座重构','桥长增至 9 m']
    order=['tight','wide','reverse','sync','mismatch','clean','noise','raw','long']
    for j,dom in enumerate('GH'):
        ax0=ax[0,j]
        ax0.axvline(0,color=slate,lw=.85)
        for i,s in enumerate(order):
            r=select(Z,test=s,domain=dom)[0]
            x,y=r['pos'],r['acc']
            ax0.plot([x,y],[i,i],color=line,zorder=1)
            ax0.scatter(x,i,edgecolor=blue,facecolor='white',s=30,lw=1,zorder=2)
            ax0.scatter(y,i,c=teal,marker='D',s=25,zorder=3)
            for t,side,color in [(x,1 if x>y else -1,blue),(y,-1 if x>y else 1,teal)]:
                ax0.annotate(f'{t:+.1f}' if abs(t)>.05 else f'{t:+.2f}',(t,i),xytext=(side*6,0),textcoords='offset points',va='center',ha='left' if side>0 else 'right',color=color,fontsize=8.2)
        ax0.set_title(['(a) 实船运动','(b) 水池运动'][j])
        ax0.set_yticks(np.arange(9),labels if j==0 else [])
        ax0.set_ylim(8.65,-.7)
        ax0.set_xlim([(-7.8,5.25),(-14.8,4.9)][j])
        ax0.tick_params(labelsize=8.5)
        ax0.set_xlabel('相对多变量预报的 RMS 变化 (%)')
        ax0.grid(axis='x',lw=.45,color='#DBE5ED')
        ax0.set_axisbelow(True)
    finish(fig,'stress')
    fig,ax=axes(1,2,2.48);fig.subplots_adjust(wspace=.33)
    for j,dom in enumerate('GH'):
        Z=select(z,domain=dom)
        a=ax[0,j]
        for n,tag in enumerate(['position','main','loose']):
            x=delta(Z,'pos','mimo') if tag=='main' else 100*(avg(Z,tag,'pos')/avg(Z,'mimo','pos')-1)
            y=100*(avg(Z,tag,'acc')/avg(Z,'mimo','acc')-1)
            a.scatter(x,y,color=[slate,teal,violet][n],marker='D',zorder=4,s=36)
            a.annotate(['0','0.10','0.50'][n],(x,y),xytext=(7,0),textcoords='offset points',va='center',fontsize=9)
        a.axhline(0,c=line,lw=.8);a.axvline(0,c=line,lw=.8)
        a.plot(0,0,'o',mec=blue,mfc='white')
        a.set_title(['(a) 实船运动','(b) 水池运动'][j])
        a.set_xlabel('位置 RMS 变化 (%)')
        a.set_ylabel('加速度 RMS 变化 (%)')
        a.margins(x=.24,y=.1)
    finish(fig,'budget')
if __name__=='__main__':diagfig()
