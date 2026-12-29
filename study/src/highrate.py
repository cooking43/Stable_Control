from report import *
def analyze():
    R=read('lifted')
    assert len(R)==672
    rows=[]
    for dom,z in group(R,'domain').items():
        for hz in ['200','20']:
            for kind in ['step','line']:
                z0=select(z,hz=hz,kind=kind)
                for tag in ['mimo','main','strict']:
                    y=select(z0,mode=tag)
                    tt=group(z0,'name')
                    d=np.array([[avg(r,tag,key)-avg(r,'mimo',key) for key in ['pos','acc']] for r in tt.values()])
                    r=dict(domain=dom,hz=hz,kind=kind,method=tag,**{k:avg(z0,tag,k) for k in ['pos','acc','tilt','rod','p95','a95']},
                      **{'delta_'+k:100*(avg(z0,tag,k)/avg(z0,'mimo',k)-1) for k in ['pos','acc','tilt','p95']},
                      both=((d[:,0]<=0)&(d[:,1]<0)).sum(),discrepancy=max(float(r['discrepancy']) for r in y),speed=max(float(r['speed']) for r in y),
                      subpeak=max(float(r['subpeak']) for r in y),stroke=max(float(r['stroke']) for r in y))
                    rows.append(r)
                    if hz=='200':
                        print(dom,kind,tag,*[round(r[k],5) for k in 'pos acc tilt delta_pos delta_acc delta_p95 both'.split()])
    write('lifted_summary',rows)
