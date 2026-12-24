"""Matched neutral clay rotations about a moving hinge with an independent lighting rig."""
from studio import *
from arc_view import joints
from clay import render,vertex_normals
from motion import helper_rotations,hinges
from bend_view import ready
import torch,cv2,argparse

def bank(a,group,side,style='actual'):
    if style=='hinges':
        m=hinges(a,[8,42,73,95,117,135,148])
        if a.profile:m=helper_rotations(a,m,a.profile)
        names=['open','light','middle','square','flex','deep','peak']
    else:
        pairs=([('squat',0),('squat',19),('squat',27),('lunge',60),('squat',43),('squat',60)] if group=='Knee'
           else [('curl',0),('curl',20),('curl',36),('curl',60),('wide',60),('row',60)])
        m=np.array([np.load(W/'perform'/'show120'/a.who/(slug+'.npz'))['mat'][i] for slug,i in pairs])
        names=[k for k,i in pairs]
    angle=a.analyze(m,side)[group.lower()]
    return m,[s+' '+str(round(v)) for s,v in zip(names,angle)]

def image_grid(a,side,group,style,angles,pixels,shading,columns):
    m,labels=bank(a,group,side,style)
    if columns:
        m=m[columns]
        labels=[labels[i]for i in columns]
    ids,width,active=joints(a,group,side)
    knee=group=='Knee'
    width=.336 if knee else .283
    a.m=m;a.set_weights()
    subset=np.flatnonzero(active)
    lut=np.full(len(active),-1)
    lut[subset]=np.arange(len(subset))
    f=lut[a.f[active[a.f].all(1)]]
    body=Skin(a,subset,normals=shading)
    v,n=body.evaluate(m,a.coefs,shading)
    poses=position(m,a.jp)[:,ids]
    rows=[[]for x in angles]
    for r,(x,b,z) in enumerate(poses):
        u,t=norm(x-b),norm(z-b)
        up=norm(u-t)
        inside=norm(u+t)
        # Neutral offsets in the source skeleton are appreciable at low bend.
        # Use the upper segment's reference surface to establish an extensor.
        ref=m[r,ids[0],:3,:3]@np.array([0,0,-1 if knee else 1.])
        ref=norm(ref-up*(ref@up))
        alpha=step((np.linalg.norm(u+t)-.09)/.58)
        inside=norm(ref+(inside-ref)*alpha)
        lateral=norm(np.cross(inside,up))*(1 if side=='Left'else -1)
        q=to_np(v[r])
        sn=to_np(n[r]) if shading else vertex_normals(q,f)
        for j,az in enumerate(angles):
            theta=np.radians(az)
            eye=-inside*np.cos(theta)+lateral*np.sin(theta)
            view=render(q,sn,f,np.zeros(len(f)),b+inside*width*.104,eye,up,width,pixels)
            cv2.putText(view,labels[r],(9,21),cv2.FONT_HERSHEY_DUPLEX,.48,(71,207,254),1,cv2.LINE_AA)
            cv2.putText(view,str(az),(10,pixels-11),cv2.FONT_HERSHEY_DUPLEX,.42,(71,207,254),1,cv2.LINE_AA)
            rows[j].append(view)
    return np.vstack([np.hstack(row)for row in rows])
def job(opts):
    for who in ([opts.who] if opts.who else PAIR):
        grids={k:[] for k in opts.parts}
        for tag in opts.tags:
            a=ready(who,tag)
            for part in opts.parts:
                board=image_grid(a,opts.side,part,opts.style,opts.angles,opts.pixels,opts.shaded,opts.columns)
                cv2.putText(board,tag,(53,opts.pixels-11),cv2.FONT_HERSHEY_DUPLEX,.49,(251,242,224),1,cv2.LINE_AA)
                grids[part].append(board)
            del a
        for name,list_ in grids.items():
            full=np.vstack(list_)
            dst=W/'review'/f'{who}-{opts.suffix}-{name}.jpg'
            assert cv2.imwrite(str(dst),full,[cv2.IMWRITE_JPEG_QUALITY,97])
            print(dst.name,full.shape,flush=True)
if __name__=='__main__':
    torch.set_num_threads(5)
    p=argparse.ArgumentParser()
    p.add_argument('suffix')
    p.add_argument('tags',nargs='+')
    p.add_argument('--style',default='actual')
    p.add_argument('--angles',type=int,nargs='+',default=[0,52,85,119,-62])
    p.add_argument('--columns',type=int,nargs='+')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--parts',nargs='+',default=['Knee','Elbow'])
    p.add_argument('--side',default='Left')
    p.add_argument('--pixels',type=int,default=289)
    p.add_argument('--shaded',action='store_true')
    job(p.parse_args())
