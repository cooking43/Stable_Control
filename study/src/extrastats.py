from report import *
def extra():
    R=read('new_windows')+read('challenge_new')
    for p in R:
        if p['mode'].startswith('max'):p['mode']='strict'
    assert len(R)==28*3*5
    tags=['main','strict','mimo_K2_0.005','mimo_world_0.005']
    pairs=[];totals=[]
    rng=np.random.default_rng(57132)
    for dom,z in group(R,'domain').items():
        for tag in tags:
            vals=[]
            for key,y in group(z,'name').items():
                assert len(y)==15 and len({(r['mode'],r['seed']) for r in y})==15
                row=dict(name=key,domain=dom,method=tag)
                for f in fields[:10]+['low','high','a2']:
                    b=avg(y,'mimo',f);a=avg(y,tag,f)
                    row['ref_'+f]=b;row[f]=a;row[f+'_pct']=100*(a/b-1) if b else 0.
                pairs.append(row);vals.append(row)
            boot=rng.integers(len(vals),size=(20000,len(vals)))
            for f in fields[:10]+['low','high','a2']:
                a,b=np.array([[s[f],s['ref_'+f]] for s in vals]).T
                D=100*(a[boot].mean(axis=1)/b[boot].mean(axis=1)-1)
                r=dict(domain=dom,method=tag,metric=f,avg=a.mean(),reference=b.mean(),pct=100*(a.mean()/b.mean()-1),
                    lo=np.percentile(D,2.5),hi=np.percentile(D,97.5),wins=int((a<=b).sum()),
                    joint=sum(p['pos_pct']<=0 and p['acc_pct']<0 for p in vals),worst=vals[(a/b).argmax()]['name'],worst_pct=100*((a/b).max()-1))
                totals.append(r)
                if f in ['pos','acc']:print(dom,tag,f,*[round(float(r[k]),5) for k in ['avg','pct','lo','hi','wins','joint']],r['worst'])
    write('new_pairs',pairs);write('new_summary',totals)
    fig,M=axes(2,2,4.52);fig.subplots_adjust(wspace=.24,hspace=.62)
    for j,dom in enumerate('GH'):
        for h,m in enumerate(['pos_pct','acc_pct']):
            ax=M[h,j]
            A=np.array([[[x[m] for x in select(pairs,domain=dom,method=t)] for t in ['main','strict']]])[0]
            n=A.shape[1];u=np.arange(n)
            ax.axhline(0,c=slate,lw=.85)
            ax.vlines(u,A[0],A[1],color=line,lw=1.2)
            for a,c,s,t in zip(A,[blue,teal],['o','D'],['组均预算','逐记录预算']):
                ax.scatter(u,a,marker=s,s=22,edgecolor=c,facecolor=c if s=='D' else 'white',lw=1.,label=t,zorder=4)
            ax.set_xticks(u[::1 if n<8 else 2],[str(i+1) for i in u[::1 if n<8 else 2]])
            ax.set_ylabel(['位置 RMS 变化 (%)','加速度 RMS 变化 (%)'][h],fontsize=8.6)
            ax.set_title(f"({['a','b','c','d'][h*2+j]}) "+['实船运动','水池运动'][j]+[' · 位置',' · 加速度'][h],fontsize=9.5)
            ax.tick_params(labelsize=8.2)
            ax.grid(axis='y',color='#DBE5ED',lw=.4)
            if h==1:ax.set_xlabel(['G 记录编号','H 记录编号'][j])
    M[1,0].legend(ncol=2,frameon=False,bbox_to_anchor=(1.12,-.33),loc='upper center')
    finish(fig,'strict')
    for dom in 'GH':
        x=select(read('challenge_test')+read('compare')+read('repeat'),domain=dom)
        for tag in ['mimo_K2_0.005','mimo_world_0.005']:
            print('post',dom,tag,*(round(f,5) for f in [avg(x,tag,'pos'),avg(x,tag,'acc'),delta(x,'pos',tag),delta(x,'acc',tag)]))
if __name__=='__main__':extra()
