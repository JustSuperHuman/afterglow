"""Trace exact cross sections and centrelines relative to the shoulder and elbow."""
from armhang import *

def slice_rings(a,m,w,side,steps=np.arange(18,274,15)):
    d=1. if side=='Left'else -1.
    anchor=a.head(side+'Arm')
    x,y,z=a.p.T
    use=(x*d>.179)&(x*d<a.elbow+.07)&(y>a.hh-.203)&(a.first>=a.offsets[1])&(a.first<a.offsets[4])
    ids=np.where(use)[0]
    lut=np.full(len(x),-1);lut[ids]=np.arange(len(ids))
    e=lut[a.edges[use[a.edges].all(1)]]
    s=Skin(a,ids,normals=False)
    b=frames(a,side,m)
    arm=m[:,a.idx[side+'Arm']]
    out=to_np(s.evaluate(m,w,False)[0])
    body=(out-np.array([0.,a.hh,0.]))*[d,1,1]*1000.
    q=(out-position(arm,anchor)[:,None])@arm[:,:3,:3]*[d*1000,1000,1000]
    source=(a.p[ids]-anchor)*[d*1000,1000,1000]
    for j,key in enumerate(q):
        a0,a1=e.T
        old=source
        for l in steps:
            # The original station includes every edge of the same
            # material ring. A second cut intersects the posed arm plane.
            for basis,coords,label in [(old,key,'material'),(key,key,'posed')]:
                x=basis[:,0]
                good=(np.minimum(x[a0],x[a1])<l)&(np.maximum(x[a0],x[a1])>=l)
                i,k=e[good].T
                t=(l-x[i])/(x[k]-x[i])
                def blend(arr):return arr[i]+(arr[k]-arr[i])*t[:,None]
                av=blend(old);present=blend(coords)
                chosen=(av[:,0]>-4)&(av[:,0]<l+101)&(av[:,0]>l-95)&(av[:,1]>-113.)
                if chosen.any():yield j,label,l,av[chosen],present[chosen],blend(body[j])[chosen]

def run(o):
    torch.set_num_threads(4)
    for tag in o.tags:
        a=ready(o.who,tag)
        m,w=select(a,o.keys,'pathTrialJ',o.motion)
        for s in o.side:
            print(a.who,s,tag,'x / outside,inside,front,back / centerY centerZ / width depth / maxX body')
            for i,kind,l,r,q,b in slice_rings(a,m,w,s,np.arange(o.low,281,o.step)):
                if o.kind!=kind:continue
                lo,hi=q.min(0),q.max(0)
                result=np.r_[lo[0]-l,hi[0]-l,hi[1],lo[1],hi[2],lo[2],(hi[1:]+lo[1:])*.5,hi[1:]-lo[1:],b[:,0].max()]
                print(o.keys[i],l,*np.rint(result).astype(int))
        del a
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('who');p.add_argument('tags',nargs='+')
    p.add_argument('--keys',nargs='+',default=['T','@8','curl/0'])
    p.add_argument('--kind',default='material')
    p.add_argument('--side',nargs='+',default=['Left'])
    p.add_argument('--low',type=int,default=30)
    p.add_argument('--step',type=int,default=20)
    p.add_argument('--motion',default='stage120')
    run(p.parse_args())
