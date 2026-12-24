"""Repair short folds without blending the opposing thighs or changing joint motion."""
from finger_web import *
from microdif import material
from seat_study import groups as categories
from stance import live

def local(a,p,m,w,rows,cut,dest,bound):
    surf=Surface(p.p,p.faces)
    hit=[];ids=[]
    active=Skin(a,p.ix,normals=False)
    for j in range(0,len(rows),62):
        r=rows[j:j+62]
        q=to_np(active.evaluate(m[r],w[r],False)[0])*1000.
        x,iv=scan(q,surf,np.arange(len(r)))
        if len(x):
            hit.append(r[x]);ids.append(p.ix[iv])
    if not hit:
        print('contact: zero',flush=True)
        return np.array([],int),0
    hit=np.concatenate(hit);ids=np.concatenate(ids)
    cat,span=categories(a,ids)
    good=(span<bound)&~np.isin(cat,['trunk','opposite'])
    r=hit[good]
    dst=W/'metrics'/f'{a.who}-{dest}-{p.id}.npz'
    np.savez(dst,r=hit,iv=ids,cat=cat,span=span,cut=cut)
    N=len(r)+int((r<cut).sum())*1000
    print(p.id,'short folds',len(np.unique(r)),'hits',len(r),'all',len(hit),'film',int(sum(r<cut)),flush=True)
    return np.unique(r),N

def patch(a,d,group,o):
    p=Patch(a,'Pelvis','')
    waist=Patch(a,'Waist','')
    p.names=list(dict.fromkeys([*p.names,*waist.names]))
    p.cols=[a.names.index(x)for x in p.names]
    g=d['groups']
    ok=np.isin(g,dict(Inner=['medial','center'],Side=['lateral'],Rear=['rear'])[group])
    ok&=(d['span']<o.bound)
    if not ok.any():return None,None
    orig=np.unique(d['source'][ok])
    index=np.isin(orig,p.vertices)
    if index.mean()<.84:raise ValueError('Pelvis patch too small')
    material(a,p,orig[index],o.radius)
    p.id=group+'Fold'
    return p,np.unique(d['rows'][ok])

def fit(a,folder,o):
    ss=np.load(W/'metrics'/f'{a.who}-{o.study}-seat.npz')
    M0,W0,rows=live(o.cap,a.who)
    m,w,l=take_data(a,o.motion)
    cut=len(m)
    M=a.canonical(np.concatenate([m,M0]),'Hips').astype('f')
    X=np.concatenate([w,complete_weights(a,M0,W0)])
    if o.support:
        from form_support import selection,install
        focus=cut+np.searchsorted(rows,np.unique(ss['rows'][ss['span']<o.bound]))
        add=selection(a,M,X,cut,focus,count=o.support,hold=float(o.hold_film)*.65,ridge=o.ridge)
        if o.report:raise ValueError('use a working copy for new channels')
        install(a,folder,o.dest,add)
        X=complete_weights(a,M,X)
    for group in o.groups:
        p,r=patch(a,ss,group,o)
        if p is None:continue
        orig=cut+np.searchsorted(rows,r)
        F=X[:,p.cols].astype('d');train_rows=np.unique(np.r_[diverse(F[:cut],o.work),cut+diverse(F[cut:],o.keep),orig])
        valid=np.arange(len(M))
        print(a.who,p.id,p.n,len(p.cols),'vertices/controls',int((p.mask>.1).sum()),'origin',r.tolist(),flush=True)
        hot,bestscore=local(a,p,M,X,valid,cut,o.dest+'0',o.bound)
        if o.report or not bestscore:continue
        score=bestscore
        o.barriers={};o.contact_rows=None
        dp=np.zeros((len(p.cols),p.n,3),'f')
        best=dp.copy()
        for n in range(o.rounds):
            critical,_=probe(a,p,o,M,X,cut)
            sel=np.unique(np.r_[train_rows,hot,critical,np.array([k[0]for k in o.barriers],int)])
            o.contact_rows=clear_contact(a,p,M,X,sel,o)
            dx=train(a,p,M,X,cut,sel,o)
            dp+=dx
            a.morphs()[np.ix_(p.cols,p.ix)]+=dx*.001
            hot,score=local(a,p,M,X,valid,cut,o.dest+str(n+1),o.bound)
            film=float(np.linalg.norm((F[:cut]@dp.reshape(len(p.cols),-1)).reshape(cut,-1,3),axis=2).max())
            print('peak workout displacement mm',round(film,4),flush=True)
            if score<bestscore:bestscore=score;best=dp.copy()
            if not len(hot):break
        a.morphs()[np.ix_(p.cols,p.ix)]+=(best-dp)*.001
        dp=best
        if not np.any(dp):continue
        sample=np.unique(np.r_[train_rows,hot,sel,diverse(F,80)])
        dn=shade(a,p,M,X,sample,np.where(sample<cut,1.8,1.),SimpleNamespace(rounds=4,ridge=.061))*o.shade
        tr=F[cut:];fix=F[:cut]
        prior=tr.T@tr/len(tr)
        G=np.linalg.solve(prior+o.hold_film*fix.T@fix/len(fix)+np.eye(len(prior))*.0005,prior)
        dn=(G@dn.reshape(len(F[0]),-1)).reshape(dn.shape).astype('f')
        mask=(np.abs(dn).max((0,2))>.00016)|(np.abs(dp).max((0,2))>.00017)
        for title,inp in [('film',fix),('motion',tr)]:
            vals=[]
            for j in range(0,len(inp),100):
                d=inp[j:j+100]@dp.reshape(len(F[0]),-1)
                vals.extend(np.linalg.norm(d.reshape(len(d),-1,3),axis=-1).max(1))
            print(p.id,title,'displacements mm',np.percentile(vals,[50,90,99,100]).round(4),flush=True)
        np.savez_compressed(folder/(o.dest+'-'+p.id+'.npz'),ix=p.ix[mask],rawIndex=p.vertices[mask],names=p.names,p=dp[:,mask]*.001,n=dn[:,mask])
        a.morphs('NORMAL')[np.ix_(p.cols,p.ix)]+=dn

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('who',choices=PAIR);p.add_argument('source');p.add_argument('dest')
    p.add_argument('--support',type=int,default=0)
    p.add_argument('--groups',nargs='+',default=['Inner','Side','Rear'])
    p.add_argument('--report',action='store_true');p.add_argument('--study',default='seat59')
    p.add_argument('--cap',default='motion59');p.add_argument('--motion',default='staged34')
    for k,v in dict(bound=86.,radius=17.,margin=.12,pressure=.23,hold_film=70.,ridge=.00067,shade=.68,
        length=1.42,area=2.25,film=9.,limit=3.8,scale=.59,low=.362,high=1.83,
        align=.55,under=.162,iters=83,work=27,keep=32,part=46,rounds=3).items():
        p.add_argument('--'+k.replace('_','-'),type=type(v),default=v)
    torch.set_num_threads(4);set_num_threads(4)
    o=p.parse_args();o.keep_planes=True
    with threadpool_limits(limits=1,user_api='blas'):
        a,folder=(ready(o.who,o.source),None)if o.report else start(o.who,o.source,o.dest)
        fit(a,folder,o)
