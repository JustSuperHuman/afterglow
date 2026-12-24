"""Anatomical extents from actual triangle cuts perpendicular to limb axes."""
from armhang import *
from scipy.spatial import ConvexHull

def rings(a,s,M,Wt,start=30,end=552,size=18):
    d=1. if s=='Left'else -1.
    pt=a.head(s+'Arm')
    L=np.linalg.norm(a.head(s+'ForeArm')-pt)*1e3
    x,y,z=a.p.T
    use=(x*d>.16)&(x*d<a.hand+.05)&(y>a.hh-.186)&(a.first>=a.offsets[1])&(a.first<a.offsets[4])
    ids=np.where(use)[0]
    lut=np.full(len(x),-1);lut[ids]=np.arange(len(ids))
    edges=lut[a.edges[use[a.edges].all(1)]]
    skin=Skin(a,ids,normals=False)
    Q=to_np(skin.evaluate(M,Wt,False)[0])
    base=(a.p[ids]-pt)*[d*1000,1000,1000]
    out=[]
    for k in range(len(M)):
        points=[]
        for b,rows in [('Arm',np.arange(start,min(end,int(L-1)),size)),('ForeArm',np.arange(int(L-1),end,size))]:
            J=M[k,a.idx[s+b]]
            bv=a.head(s+b)
            q=(Q[k]-position(J,bv))@J[:3,:3]*[d*1000.,1000.,1000.]
            if b=='ForeArm':q[:,0]+=L
            ll,rr=edges.T
            x=q[:,0]
            for h in rows:
                mask=(np.minimum(x[ll],x[rr])<h)&(np.maximum(x[ll],x[rr])>=h)
                i,j=edges[mask].T
                t=(h-x[i])/(x[j]-x[i])
                raw=base[i]+(base[j]-base[i])*t[:,None]
                pos=q[i]+(q[j]-q[i])*t[:,None]
                keep=(abs(raw[:,0]-h)<76.)&(raw[:,1]>-110.)&(raw[:,0]>-8.)
                pos=pos[keep]
                raw=raw[keep]
                if len(pos)<5:continue
                lo,hi=pos.min(0),pos.max(0)
                arc=ConvexHull(pos[:,1:])
                outer=raw[np.argmax(pos[:,1])]
                points.append(np.r_[h,hi[1]-lo[1],hi[2]-lo[2],arc.area,hi[1],lo[1],hi[2],lo[2],outer])
        out.append(np.stack(points))
    return np.stack(out)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('who');p.add_argument('tag');p.add_argument('cap')
    p.add_argument('--keys',nargs='+',default=['T','release/0','release/56'])
    p.add_argument('--side',nargs='+',default=['Left']);p.add_argument('--step',type=int,default=20)
    o=p.parse_args()
    torch.set_num_threads(3)
    a=ready(o.who,o.tag)
    m,w=select(a,o.keys,'pathTrialJ',o.cap)
    for s in o.side:
        values=rings(a,s,m,w,30,535,o.step)
        print(o.who,o.tag,s,' / '.join(o.keys),'[width depth perimeter] / outside,inside,front,back,outer stock X,Y,Z')
        for i in range(values.shape[1]):
            v=values[:,i]
            print(int(v[0,0]),'  '.join(' '.join(str(int(x))for x in row)for row in np.rint(v[:,1:4])),*v[1,4:].round().astype(int))
        np.save(W/'metrics'/f'arm-{o.tag}-{o.cap}-{s}.npy',values)

