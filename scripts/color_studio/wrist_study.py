"""Inspect the radial and ulnar sides of each wrist in the forearm frame."""
from armhang import *
from domain import Patch
from fold_landmarks import ray
from threadpoolctl import threadpool_limits
import gc

def examine(a,o,side):
    patch=Patch(a,'Wrist',side)
    ids=patch.ix
    s=1 if side=='Left' else -1
    m,w=select(a,o.keys,motion=o.motion)
    raw=(a.p[ids]-a.head(side+'Hand'))*1e3*[s,1.,1.]
    pose,n=map(to_np,Skin(a,ids).evaluate(m,w))
    A,E,H=[a.idx[side+k] for k in ['ForeArm','Hand','HandMiddle1']]
    pt=position(m[:,E],a.jp[E])
    R=m[:,A,:3,:3]*[s,1.,1.]
    rel=(pose-pt[:,None])@R*1e3
    Z=R[:,:,2];Y=R[:,:,1];X=R[:,:,0]
    stats=a.analyze(m,side)
    for k in ('fore-twist','hand-swing','hand-twist'):print(a.who,side,k,stats[k].round(1))
    strips=[]
    for j,v in enumerate(pose):
        frames=[]
        for view in o.views:
            angle=np.radians(view)
            axis=Y[j]*np.cos(angle)+Z[j]*np.sin(angle)
            up=-X[j]
            ref=pt[j]-X[j]*.012
            shade=vertex_normals(v,patch.faces) if not o.raw else n[j]
            img=render(v,shade,patch.faces,np.zeros(len(patch.faces)),ref,axis,up,o.width*.001,o.px,aa=o.aa)
            cv2.putText(img,side+' '+o.keys[j]+' '+str(view),(6,16),cv2.FONT_HERSHEY_DUPLEX,.41,(50,206,255),1,cv2.LINE_AA)
            if o.inspect:
                _,points=ray(v*1000.,patch.faces,axis,up,ref*1000.,o.width,o.px)
                np.savez(W/'metrics'/(o.name+'-'+a.who[:2]+side+'-'+o.keys[j].replace('/','_')+'-'+str(view)+'.npz'),points=points,raw=raw,src=v*1e3,idx=a.first[ids])
            frames.append(img)
        strips.append(np.hstack(frames))
    return np.vstack(strips)
def run(o):
    set_num_threads(4);torch.set_num_threads(3);cv2.setNumThreads(2)
    base=o.keys.copy()
    for who in ([o.who]if o.who else PAIR):
        o.keys=[k.replace('flexion','curl'if who==PAIR[0]else 'wide')for k in base]
        tiles=[]
        for tag in o.tags:
            a=ready(who,tag)
            for side in o.sides:
                tiles.append(examine(a,o,side))
            del a;gc.collect()
        cv2.imwrite(str(W/'review'/(o.name+'-'+who[:2]+'.png')),np.hstack(tiles))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('tags',nargs='+');p.add_argument('--who',choices=PAIR)
    p.add_argument('--keys',nargs='+',default=['T','release/90','flexion/60','lunge/60'])
    p.add_argument('--motion',default='staged19')
    p.add_argument('--sides',nargs='+',default=['Right'])
    p.add_argument('--views',type=int,nargs='+',default=[-90,0,75,181])
    p.add_argument('--raw',action='store_true');p.add_argument('--inspect',action='store_true')
    p.add_argument('--width',type=float,default=214.)
    p.add_argument('--px',type=int,default=324)
    p.add_argument('--aa',type=int,default=2)
    with threadpool_limits(limits=1,user_api='blas'):run(p.parse_args())

