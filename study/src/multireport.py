from highrate import *
def report():
    analyze()
    R=read('foh_test');extra=read('micro')
    assert len(extra)==56 and len(R)==336
    for v in extra:v['reg']=('0.001' if v['domain']=='G' else '0.004')
    A=R+extra
    rows=[];pair=[];rng=np.random.default_rng(792)
    for dom,z in group(A,'domain').items():
        for key,s in group(z,'reg').items():
            for tag,t in group(s,'mode').items():
                assert len(t)==(14 if dom=='G' else 42)
                diffs=[]
                for nm,y in group(s,'name').items():
                    d=[avg(y,tag,k) for k in ['pos','acc','tilt','p95','a95']]
                    b=[avg(y,'mimo',k) for k in ['pos','acc','tilt','p95','a95']]
                    diffs.append([d,b])
                    pair.append(dict(name=nm,mode=tag,reg=key,domain=dom,pos=d[0],acc=d[1],tilt=d[2],p95=d[3],a95=d[4],pos_change=100*(d[0]/b[0]-1),acc_change=100*(d[1]/b[1]-1)))
                a,b=np.array(diffs).transpose(1,0,2)
                boot=rng.integers(len(a),size=(20000,len(a)))
                D=100*(a[boot].mean(1)/b[boot].mean(1)-1)
                lo,hi=np.percentile(D,[2.5,97.5],axis=0)
                v=100*(a.mean(0)/b.mean(0)-1)
                r=dict(group=dom,reg=key,mode=tag,**{k:avg(t,tag,k) for k in ['pos','acc','tilt','rod','p95','a95']},
                     pos_pct=v[0],pos_lo=lo[0],pos_hi=hi[0],acc_pct=v[1],acc_lo=lo[1],acc_hi=hi[1],tilt_pct=v[2],p95_pct=v[3],a95_pct=v[4],
                     both=((a[:,0]<=b[:,0])&(a[:,1]<b[:,1])).sum(),pw=(a[:,0]<=b[:,0]).sum(),aw=(a[:,1]<b[:,1]).sum(),
                     check=max(float(r['discrepancy']) for r in t),speed=max(float(r['speed']) for r in t),subpeak=max(float(r['subpeak']) for r in t))
                print(dom,key,tag,*[round(float(r[k]),5) for k in 'pos acc tilt pos_pct acc_pct p95_pct both aw'.split()])
                rows.append(r)
    write('micro_summary',rows);write('micro_pairs',pair)
    fig,M=axes(1,2,2.85);fig.subplots_adjust(wspace=.32)
    for j,dom in enumerate('GH'):
        ax=M[0,j]
        z=[s for s in rows if s['reg']!='0.064' and s['group']==dom]
        labels=['多变量预报','组均预算原系数','逐记录原系数','子步校准']
        tags=['mimo','main','strict','micro']
        for n,tag in enumerate(tags):
            p=select(z,mode=tag)[0]
            x,y=p['pos'],p['acc']
            c=[blue,slate,violet,teal][n]
            ax.scatter(x,y,c=c,s=39,marker='D' if n==3 else 'o',zorder=3)
            dx=6 if n in (0,3) else -6
            dy=[5,-8,7,-10][n]
            ax.annotate(labels[n],(x,y),xytext=(dx,dy),textcoords='offset points',ha='left' if dx>0 else 'right',color=c,fontsize=8)
        ax.margins(x=.35,y=.26)
        ax.set_xlabel('位置 RMS (mm)');ax.set_ylabel('加速度 RMS (m/s²)')
        ax.grid(c='#DFEBF1',lw=.5)
        ax.set_title(['(a) 实船运动 · 200 Hz','(b) 水池运动 · 200 Hz'][j])
    finish(fig,'lifted')
if __name__=='__main__':report()
