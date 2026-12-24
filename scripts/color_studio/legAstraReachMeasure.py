"""Measure angular clearance on the material surface, in both directions."""
from legAstraReachPilot import *


def feature(a,m,side):
    p=anchors(a,m,side)
    sign=1. if side=='Left'else -1.
    v=norm(p['knee']-p['hip'])
    out=gate(p)
    axis=m[:,a.idx['Hips'],:3,:3]
    d=np.einsum('nij,ni->nj',axis,v)*[sign,1.,1.]
    sh=np.einsum('nij,ni->nj',axis,norm(p['foot']-p['knee']))*[sign,1.,1.]
    body=norm(p['clav']-p['mid'])
    trunk=np.einsum('nij,ni->nj',axis,body)*[sign,1.,1.]
    dot=lambda x,y:np.einsum('ij,ij->i',x,y)
    def pt(g):
        return 1.e3*position(m[:,a.idx[g]],a.head(g))
    sp=pt('Spine')
    s1=pt('Spine1')
    # Spinal landmarks and coarse abdominal center candidates.
    dirs=np.array([dot(v,norm(point-p['hip']))for point in [sp,s1,p['clav'],s1+.5*(p['hip']-p['mid']),sp+.5*(p['hip']-p['mid'])]]).T
    chest=np.array([dot(v,m[:,a.idx[b],:3,1])for b in ['Spine','Spine1','Spine2']]).T
    hip=np.einsum('nij,ni->nj',axis,p['hip']-p['mid'])*[sign,1.,1.]
    return np.column_stack([out,p['thigh'],p['shin'],p['bend'],d,sh,trunk,dirs,chest,hip,
                           p['foot'][:,1],p['toes'][:,1],p['other'][:,1],p['toe2'][:,1]])


def signals(a,r,d,side):
    values=[]
    for i in range(0,len(r.store),1024):
        m=r.matrices(slice(i,i+1024))
        values.append(feature(a,m,side))
    D=np.concatenate(values)
    mask=d['side']==side[0]
    rows=d['rows'][mask]
    counts=np.bincount(rows,minlength=len(D))
    span=np.zeros(len(D))
    np.maximum.at(span,rows,d['span'][mask])
    return D,counts,span


def measure(a,r,d,side,opt):
    t=time.monotonic()
    D,counts,span=signals(a,r,d,side)
    airborne=(D[:,0]>.99)&(counts>0)
    rows=np.flatnonzero(airborne)
    candidates=(D[:,0]>0)&(D[:,2]>.35)&(D[:,3]>.25)&(D[:,1]<.7)
    print(a.who,side,'air',np.count_nonzero(airborne),int(counts[airborne].sum()),
          'low',np.count_nonzero((D[:,0]<=.99)&(counts>0)),int(counts[(D[:,0]<=.99)].sum()),
          'candidates',np.count_nonzero(candidates),flush=True)
    target=path(opt.out,a.who)/f'legAstraReach{side}.npz'
    m,w=motion(a,r,rows)
    watch=Contact(a,side)
    ref,actual=watch.eval(m,w)
    mismatch=ref[:,0]-counts[rows]
    print('exact baseline delta',np.sum(abs(mismatch)),rows[abs(mismatch)>0][:12],flush=True)
    minimum=np.zeros((len(rows),len(opt.lateral),4))
    for kk,k in enumerate(opt.lateral):
        axis=direction(a,m,side,k)
        lo=np.zeros(len(m));hi=np.full(len(m),31.5)
        # Sample the continuous surface, then use the approximate threshold as
        # an optimization guide only. Every proposed rule gets an independent
        # forward check on all activated poses.
        for _ in range(8):
            phi=.5*(lo+hi)
            y,u=change(a,m,w,side,axis,phi)
            hit,_=watch.eval(y,u)
            bad=hit[:,0]>0
            lo=np.where(bad,phi,lo)
            hi=np.where(bad,hi,phi)
        y,u=change(a,m,w,side,axis,hi)
        check,_=watch.eval(y,u)
        minimum[:,kk,0]=hi
        minimum[:,kk,1:]=np.column_stack([check[:,0],norm1(anchors(a,y,side)['foot']-anchors(a,m,side)['foot']),
                                            norm1(anchors(a,y,side)['knee']-anchors(a,m,side)['knee'])])
        print('lat',k,'maximum',hi.max().round(2),'residual',int(check[:,0].sum()),'sec',round(time.monotonic()-t,1),flush=True)
    np.savez_compressed(target,F=D.astype('f'),counts=counts,span=span,rows=rows,minimum=minimum,lateral=opt.lateral)
    for lo,hi,j,n,dist in windows(d,side):
        sel=(rows>=lo)&(rows<=hi)
        if not sel.any():continue
        i=np.flatnonzero(sel)[np.argmax(minimum[sel,0,0])]
        dot=D[rows[i]]
        print('peak',rows[i],n,'angle',minimum[i,:,0].round(1),'body',dot[1:4].round(2),
              'pelvis',dot[8:11].round(2),'lean',dot[14:17].round(2),'center',dot[17:22].round(2),
              'spine',dot[22:25].round(2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='Measure')
    p.add_argument('--who',nargs='+',choices=list(TAG),default=list(TAG))
    p.add_argument('--side',nargs='+',choices=SIDES,default=['Right','Left'])
    p.add_argument('--lateral',nargs='+',type=float,default=[.38])
    opt=p.parse_args()
    for who in opt.who:
        a=ready(who,SOURCE)
        r=Reader(a,BANK);d=read(who)
        for side in opt.side:measure(a,r,d,side,opt)
        del a,r,d
        gc.collect()
