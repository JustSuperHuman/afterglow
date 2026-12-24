"""Matched forearm and elbow-shape plates, actual posed normals, scale in millimetres."""
from astraskin_elbow_scan import *

def frame(p,rows,edit=None):
    t=SimpleNamespace(ids=np.arange(p.n),index=np.arange(p.n))
    block=posed_block(p,t,edit)
    q,n,_=block.transform(rows)
    return (q-p.pt[rows,None])@p.T[rows],n@p.T[rows]
def panel(p,key,q,n,axis,width,px=262,center=None,marked=False):
    if center is None:center=np.array([0.,0.,-27.])
    up=np.array([0.,1.,0.])
    c=np.zeros(len(p.f))
    if marked:
        surf=Surface(p.b,p.f)
        A,B=surf.pairs(q)
        if len(A):
            hit=np.unique(np.c_[A,B])
            c[np.isin(p.f,hit).any(1)]=.67
    picture=render(q,n,p.f,c,center,norm(axis),up,width,px,aa=2)
    cv2.rectangle(picture,(0,0),(px,21),(21,21,19),-1)
    cv2.putText(picture,key,(7,15),cv2.FONT_HERSHEY_SIMPLEX,.42,(235,227,211),1,cv2.LINE_AA)
    return picture
def cases(p):
    h=p.hinge;f=p.dense
    return {('mr-color','Left'):[47762,47890,53618,f+1246,h+151,h+158],
            ('mr-color','Right'):[10351,32401,32412,f+1240,h+151,h+158],
            ('ms-color','Left'):[47890,47892,f+1246,h+151,h+158],
            ('ms-color','Right'):[47890,f+1246,h+151,h+158]}[(p.actor,p.side)]
def sheet(p,label='base',rows=None,edit=None,px=236,mm=278.,mark=True):
    if rows is None:rows=cases(p)
    rows=np.asarray(rows)
    axes=[np.array(v)for v in [[1.,.02,-.24],[.53,.36,-1.],[-1.,-.05,-.28],[-.17,.05,1.]]]
    before=frame(p,rows)
    if edit is not None:after=frame(p,rows,edit)
    strips=[]
    for j,r in enumerate(rows):
        for variant,(points,normals)in enumerate([before,after]if edit is not None else [before]):
            q,n=points[j],normals[j]
            key=(str(r) if r<p.dense else source_name(p,r).split('/',1)[1])+'   '+str(round(p.theta[r],1))
            key+='   '+('after' if variant else 'source')
            strips.append(np.hstack([panel(p,key,q,n,axis,mm,px,marked=mark and i==1)for i,axis in enumerate(axes)]))
    target=OUT/f'{p.name}-{label}.jpg'
    cv2.imwrite(str(target),np.vstack(strips),[cv2.IMWRITE_JPEG_QUALITY,96])
    print(target,flush=True)

if __name__=='__main__':
    parser=select_arguments()
    parser.add_argument('--label',default='base')
    parser.add_argument('--rows',type=int,nargs='+')
    parser.add_argument('--keys',default='pure')
    parser.add_argument('--px',type=int,default=228)
    args=parser.parse_args()
    for actor in args.who:
        for side in args.sides:
            p=read(actor,side,keys=args.keys)
            edit=from_patch(p,args.label)if args.label!='base'else None
            sheet(p,args.label,args.rows,edit,args.px)
            del p
            gc.collect()
