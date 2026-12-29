"""Post-primary design. Freeze by validation counts, then mean acceleration."""
from formal import *
strict={'G':'max_0.4_0.4_0.4','H':'max_0.1_0.1_0.05'}
def check_lock():
    rows=list(csv.DictReader((OUT/'robval.csv').open()))
    for dom in 'GH':
        def data_for(tag):
            return np.array([[float(r[f]) for f in ['pos','acc']] for r in rows if r['domain']==dom and r['mode']==tag])
        b=data_for('mimo')
        def rank(m):
            a=data_for(m)
            return (-int(np.sum((a[:,0]<=b[:,0])&(a[:,1]<b[:,1]))),a[:,1].mean())
        assert min({r['mode'] for r in rows if r['mode'].startswith('max_')},key=rank)==strict[dom]
if __name__=='__main__':
    check_lock()
    run('new_windows',[(name,start,n,971317+ix+start*100,'base',['mimo','main',strict[name[0]]],{})
                for ix,name in enumerate(G+H) for start,n in [(290,50),(630,40),(805,45)]],12)
