"""Rotating view of the olecranon, elbow epicondyles and forearm attachments."""
from section import project,section
from clay import vertex_normals,render
from armhang import *
from domain import Patch

def probes(a,side,tag,o):
    p=Patch(a,'Elbow',side)
    t=1. if side=='Left'else -1.
    frames=[]
    labels=[]
    for k in o.keys:
        if k.isnumeric():
            m=synthetic(a,{s+'ForeArm':orient(np.array([0.,-j,0.]),np.array([np.radians(float(k))]))for s,j in zip(SIDES,[1.,-1.])})
            m=helper_rotations(a,m,a.profile)
        else:
            slug,frame=k.split('/')
            file=W/'perform'/o.cap/a.who/(slug+'.npz')
            if not file.is_file():file=W/'perform'/'stage120'/a.who/(slug+'.npz')
            m=np.load(file)['mat'][[int(frame)]]
        labels.append(k)
        frames.append(m[0])
    M=np.stack(frames)
    wt=coefficients(a,M)
    skin=Skin(a,p.ix)
    q,n=map(to_np,skin.evaluate(M,wt))
    b,T,theta=project(a,p,M)
    local=(q*1e3-b[:,None])@T
    r=(a.p[p.ix]-a.head(side+'ForeArm'))*1e3
    raw=np.stack((-r[:,1],-t*r[:,0],-r[:,2]),1)
    rows=[[]for az in o.angles]
    n=n@T
    for j,key in enumerate(labels):
        z=local[j];phi=theta[j]
        normal=vertex_normals(z,p.faces) if o.geo else n[j]
        outer=z[:,2].argmax()
        print(tag,key,'angle',round(phi,1),'tip',z[outer].round(1),'T mm',raw[outer].round(1))
        summary=[]
        for val in [-74,-54,-36,-24,-12,0,12,24,36,54,74]:
            sample=section(z,p.faces,raw,1,val).reshape(-1,6)
            x=sample[:,0]
            r=sample[sample[:,2].argmax()]
            summary.append([x.min(),x.max(),r[2],r[0],r[3],r[4]])
        print('medial/lateral width, highest z, x, T x,y by station',np.array(summary).round().astype(int).T,flush=True)
        if not o.px:continue
        for i,azi in enumerate(o.angles):
            u=np.radians(azi)
            axis=norm(np.array([-np.sin(u),o.tilt,np.cos(u)]))
            up=np.array([0.,1.,0.])
            origin=np.array([21. if a.who==PAIR[0]else 10.,0.,o.offset])
            frame=render(z,normal,p.faces,np.zeros(len(p.faces),'f'),origin,axis,up,o.span,o.px,aa=o.aa)
            cv2.putText(frame,key+' '+str(round(phi))+' '+str(azi),(6,17),cv2.FONT_HERSHEY_DUPLEX,.4,(89,192,248),1,cv2.LINE_AA)
            rows[i].append(frame)
    if o.px:
        out=np.vstack([np.hstack(x)for x in rows])
        cv2.putText(out,tag+' '+side,(3,out.shape[0]-8),cv2.FONT_HERSHEY_DUPLEX,.42,(100,202,249),1,cv2.LINE_AA)
        return out

def run(o):
    torch.set_num_threads(3);cv2.setNumThreads(3)
    plates=[]
    for tag in o.tags:
        a=ready(o.who,tag)
        plates.append(probes(a,o.side,tag,o))
        del a
    if o.px:cv2.imwrite(str(W/'review'/(o.out+'.png')),np.vstack(plates))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out');p.add_argument('who');p.add_argument('cap');p.add_argument('tags',nargs='+')
    p.add_argument('--side',default='Left')
    p.add_argument('--geo',action='store_true')
    p.add_argument('--keys',nargs='+',default=['5','55','90','123','145'])
    p.add_argument('--angles',nargs='+',type=int,default=[0,46,93,142])
    p.add_argument('--offset',type=float,default=-22.)
    p.add_argument('--px',type=int,default=325);p.add_argument('--aa',type=int,default=2)
    p.add_argument('--tilt',type=float,default=.049)
    p.add_argument('--span',type=float,default=292.)
    run(p.parse_args())
