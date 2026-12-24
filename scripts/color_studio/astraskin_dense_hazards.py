"""Exact narrow-phase audit after conservative jaw and cranium proximity screens."""
from astraskin_dense_search import *

def choose(kind,screen):
    data=screen['results']
    i,j=(1,2) if kind=='nape' else (0,8)
    return np.flatnonzero((data[:,i]<16.)|(data[:,j]<.115))

def check(a,r,kind,screen,limit=0):
    rows=choose(kind,screen)
    if limit:rows=rows[:limit]
    if kind=='throat':
        from astraskin_dense_throat import front
        p=front(a)
    else:p=region(a,kind)
    if kind=='nape':hinge=(p.b[:,1]<1644.)
    else:hinge=(p.b[:,1]<1532.)
    surf=Surface(p.b,p.faces)
    broad=Quick(a,p.ids)
    contacts=[]
    t=time.monotonic()
    print(kind,'rows',len(rows),flush=True)
    for ix in range(0,len(rows),56):
        ids=rows[ix:ix+56]
        m=r.matrices(ids)
        w=complete_weights(a,m,r.coefs(ids),r.spec['shapes'])
        q=broad.fast(a.canonical(m,'Spine2'),w)*1000.
        c=surf.count(q)
        for i in np.flatnonzero(c):
            e,f=surf.pairs(q[i])
            hit=np.c_[e,f]
            hit=hit[hinge[hit].any(1)]
            if not len(hit):continue
            pts=p.b[hit]
            x,y=pts[:,:2].mean(1),pts[:,2:].mean(1)
            gap=length(x-y)
            j=np.argmax(gap)
            label=int(ids[i])
            contacts.append(dict(row=label,name=r.name(label),count=len(hit),span=float(gap[j]),x=x[j].tolist(),y=y[j].tolist(),
                                 lo=pts.min((0,1)).tolist(),hi=pts.max((0,1)).tolist()))
    for u,v in runs([c['row']for c in contacts]):
        s=max((c for c in contacts if u<=c['row']<=v),key=lambda a:a['span'])
        print(u,v,'peak row',s['row'],'pts',np.rint([s['x'],s['y']]).astype(int).tolist(),'span',round(s['span'],1),flush=True)
    print('elapsed',round(time.monotonic()-t,2),flush=True)
    return dict(selected=len(rows),events=contacts)
if __name__=='__main__':
    u=argparse.ArgumentParser()
    u.add_argument('tag');u.add_argument('name')
    u.add_argument('--kinds',nargs='+',default=['nape','chest'])
    u.add_argument('--limit',type=int,default=0)
    u.add_argument('--screen',default='original-shoot101')
    u.add_argument('--secondary')
    o=u.parse_args()
    a=ready('mr-color',o.tag)
    r=Reader(a,'set100')
    screen=dict(np.load(OUT/(o.screen+'-hazards.npz')))
    if o.secondary:
        with np.load(OUT/(o.secondary+'-hazards.npz')) as alt:
            screen['results']=np.minimum(screen['results'],alt['results'])
    if o.name!='original':apply_both(a,o.name)
    for kind in o.kinds:save_summary(f'{o.name}-{o.tag}-{kind}-events',check(a,r,kind,screen,o.limit))
