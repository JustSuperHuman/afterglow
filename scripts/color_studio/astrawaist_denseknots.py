"""Read geometry and material constraint diagnostics for the short crease.""" 
from astrawaist_denseiterate import *
torch.set_num_threads(2)
set_num_threads(2)

def diagnose(o):
    a=ready(o.who,o.base)
    r=Reader(a,o.timeline)
    d=archive(path(o.who,o.tag,'library-new.npz'))
    if 'rows' not in d:return
    sel=(d['bound']<o.cap)&(d['spread']<10.)
    rows,ia=np.unique(d['rows'][sel],return_inverse=True)
    if not len(rows):return
    m,c=read(a,r,rows)
    knots,u=lookup(d['iv'][sel])
    s=Skin(a,knots)
    q,n=s.evaluate(m,c)
    q=to_np(q)*1e3;n=to_np(n)
    axis,gap=separating(q,u,ia)
    rec=constraints(a,r,d['rows'][sel],d['iv'][sel],d['cc'][sel],margin=.15)
    p=a.p[knots]*1000.
    for item in np.unique(rec['cc']):
        use=rec['cc']==item
        j=ia[use][0]
        w=u[use]
        x1=w[:,:2].ravel();x2=w[:,2:].ravel()
        x=w[:,:2]
        y=w[:,2:]
        pts=q[j,w]
        first=n[j,x].mean(1);last=n[j,y].mean(1)
        axis0=rec['axis'][use]
        def stat(a,b):return np.sum(a*b,axis=-1)
        def med(a):return np.round(np.percentile(a,[10,50,90]),2).tolist()
        print(rows[j],'#',item,'pairs',len(w),'cap',round(float(d['bound'][sel][use][0]),1),
              'material',np.round(p[w].min((0,1)),1).tolist(),np.round(p[w].max((0,1)),1).tolist(),
              'now',med(gap[use]),'relaxed',med(rec['need'][use]),rec['alpha'][use][0],
              'normals',med(stat(first,last)),'axis now vs n1-n2',med(stat(axis[use],first-last)*.5),
              'relaxed axis vs n1-n2',med(stat(axis0,first-last)*.5),flush=True)
        if not o.compact:
            for x0 in [np.unique(x1),np.unique(x2)]:
                Y=np.column_stack((knots[x0],p[x0],q[j,x0],n[j,x0]))
                print('  ',np.round(Y,2).tolist())
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('--who',default='ms-color')
    ap.add_argument('--timeline',default='set178')
    ap.add_argument('--base',default='figure177')
    ap.add_argument('--cap',type=float,default=75.)
    ap.add_argument('--compact',action='store_true')
    diagnose(ap.parse_args())
