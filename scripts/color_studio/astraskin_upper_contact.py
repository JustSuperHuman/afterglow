"""Contact episode bins and verified controls used by the deep elbow test."""
from astraskin_upper_inspect import *
def inspect(p):
    d=shots(p)
    n=p.dense
    w=arm_weights(p);k=p.joint_names[p.j[:,0]]
    for label,sel in [('dense',np.arange(n)),('staged',p.film[:p.staged]),('extra',p.film[p.staged:]),('hinge',p.axis)]:
        z=d.stats[sel];ix=sel[z[:,0].argmin()]
        print(p.side,label,len(sel),int(z[:,2].sum()),'negative poses',int((z[:,2]>0).sum()),'min',round(float(z[:,0].min()),4),
              'worst',ix,source_name(p,ix),'F',round(float(abs(p.F[ix,:p.allowed]).max()),3))
        if z[:,0].min()<0. and label=='hinge':
            print([(str(a),round(float(v),3))for a,v in zip(p.names,p.F[ix])if abs(v)>.001])
    bad=(d.ratio<0.)
    u=p.f[d.tri[bad]]
    print('neg anatomy',np.percentile(w[u].mean(1),[0,2,10,25,50,75,100]).round(3))
    sel=np.where(d.r==53618)[0]
    if len(sel):print('53618',d.ratio[sel].round(3),'arm',w[p.f[d.tri[sel]]].mean(1).round(3))
    rows=np.unique(np.r_[p.risk,p.axis,np.flatnonzero(d.stats[:,0]<-.01)])
    x=Poses(p,np.arange(p.n))
    m=Surface(p.b,p.f)
    records=[]
    for j in range(0,len(rows),72):
        r=rows[j:j+72];q,_,_=x.transform(r,fast=True,normals=False)
        t=SimpleNamespace(ids=np.arange(p.n),surfaces=[m])
        collect(t,records,r,q)
    arr=np.concatenate(records)
    hits,iv=arr[:,0],arr[:,1:]
    span=length(p.b[iv[:,:2]].mean(1)-p.b[iv[:,2:]].mean(1))
    for label,cond in [('dense',hits<n),('staged',(hits>=n)&(hits<p.hinge)),('hinge',hits>=p.hinge)]:
        a=span[cond]
        if len(a):print(label,'all',len(a),'bound',int((a<150.).sum()),'span',np.percentile(a,[0,25,50,75,100]).round(1))
    print('arm statistic')
    aa=w[iv[:,:2]].mean(1);bb=w[iv[:,2:]].mean(1)
    for low,high in [(0.,20.),(20.,50.),(50.,100.),(100.,150.)]:
        ok=(span>=low)&(span<high)
        if not ok.any():continue
        u=aa[ok];v=bb[ok]
        print(low,high,'n',len(u),'strongest',np.percentile(np.maximum(u,v),[0,5,50,95,100]).round(2),
              'difference',np.percentile(abs(u-v),[0,5,50,95,100]).round(2))
    np.savez(OUT/f'{p.name}-base-primary.npz',rows=hits,iv=iv,span=span,samples=rows)
    episodes(p)
if __name__=='__main__':
    for side in SIDES:
        p=upper(side,keys='all')
        inspect(p)
        del p
        gc.collect()
