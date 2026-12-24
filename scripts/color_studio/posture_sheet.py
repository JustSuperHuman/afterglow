"""Inspect difficult imported motion before and after transfer, in a common chest or hip frame."""
from arcshots import *
from pressure import whole

def print_poses(a,src,dst,side,kind,ids,views,px,base):
    arm=kind=='Shoulder'
    joint=side+('Arm' if arm else 'UpLeg')
    sign=1 if side=='Left' else -1
    t,f=whole(a,kind,side)
    surf=Surface(a.p[t],f)
    x,y,z=a.p.T
    region=(a.first>=a.offsets[1])&(a.first<a.offsets[4])
    region&=y>a.hh-.68 if arm else (y>a.hy-.60)&(y<a.hy+.48)
    use=np.where(region)[0]
    lut=np.full(len(x),-1);lut[use]=np.arange(len(use))
    assert (lut[t]>=0).all()
    tris=lut[a.f[region[a.f].all(1)]]
    s=Skin(a,use)
    up=np.array([0.,1.,0.])
    camera=a.head(joint)+np.array([-.056*sign,-.122,.053])if arm else a.head('Hips')
    result=[]
    pairs=[]
    for cap in (src,dst):
        m,w,labels=bank(a,cap)
        R=a.canonical(m,'Spine2'if arm else'Hips')
        pos=position(R,a.jp)
        pairs.append((R,w,labels,pos))
    slope=pairs[1][3]-pairs[0][3]
    E,A,H=[1000.*np.linalg.norm(slope[:,a.idx[side+k]],axis=-1)for k in (('ForeArm','Arm','Hand')if arm else ('Leg','UpLeg','Foot'))]
    print('worst',np.argsort(E)[-6:],np.round(np.sort(E)[-6:]),flush=True)
    for r in ids:
        row=int(r) if int(r)>=0 else int(np.argsort(E)[int(r)])
        stages=[]
        for R,w,labels,P in pairs:
            q,n=s.evaluate(R[row:row+1],w[row:row+1])
            q=to_np(q[0]);n=to_np(n[0])
            I,J=surf.pairs(q[lut[t]]*1000.)
            v=np.zeros(len(q),'f')
            v[lut[t[I]]]=-1.;v[lut[t[J]]]=1.
            color=v[tris].mean(1)
            images=[]
            for axis in views:
                image=render(q,n,tris,color,camera,np.array(axis)*[sign,1,1],up,.98 if arm else 1.12,px,aa=1)
                images.append(image)
            strip=np.hstack(images)
            cv2.putText(strip,str(row)+'   '+str(len(I)),(9,22),cv2.FONT_HERSHEY_DUPLEX,.44,(14,240,255),1,cv2.LINE_AA)
            stages.append(strip)
        print(row,labels[row],'clavicle/elbow/wrist',np.round([A[row],E[row],H[row]],1),flush=True)
        result.append(np.hstack(stages))
    cv2.imwrite(str(W/'review'/(base+'.png')),np.vstack(result))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('src')
    ap.add_argument('dest')
    ap.add_argument('who')
    ap.add_argument('side')
    ap.add_argument('out')
    ap.add_argument('rows',nargs='+',type=int)
    ap.add_argument('--kind',default='Shoulder')
    ap.add_argument('--px',type=int,default=280)
    ap.add_argument('--rear',action='store_true')
    o=ap.parse_args()
    set_num_threads(4);torch.set_num_threads(3)
    print_poses(ready(o.who,o.tag),o.src,o.dest,o.side,o.kind,o.rows,[[-.18,.14,-1.],[.86,-.32,-.64]] if o.rear else [[.32,.15,.91],[.96,.29,.24]],o.px,o.out)
