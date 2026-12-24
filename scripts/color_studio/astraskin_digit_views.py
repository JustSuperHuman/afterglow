"""Small physical-scale clay proofs using the original skinned custom normals."""
from astraskin_digit_finish import *
from clay import raster

def axes():
    k=np.arange(76)
    alt=(k+.5)*2./len(k)-1.
    az=k*np.pi*(np.sqrt(5.)-1.)
    ring=np.sqrt(1.-alt*alt)
    return np.column_stack([ring*np.cos(az),ring*np.sin(az),alt])

def project(q,n,c,mid,axis,up,width,faces,px=82):
    u=norm(np.cross(up,axis))
    l=norm(np.cross(axis,u))
    basis=np.array([u,l,axis]).T
    v=(q-mid)@basis*px/width
    v[:,0]+=px*.5;v[:,1]=px*.5-v[:,1]
    z,t=raster(v.astype('f'),faces.astype('i'),(n@basis).astype('f'),c.astype('f'),px,px)
    return z,t
def camera(q,v,n,b,focus,weight,mid,width,f):
    opts=axes()
    # Keep central detail in a real exterior view, no cutaways.
    axis=None;score=-1.
    change=weight[f].max(1)
    marker=focus[f].max(1)
    part=change*(.34+.66*marker)+.9*marker
    for a in opts:
        up=np.array([0.,1.,0.])if abs(a[1])<.90 else np.array([0.,0.,1.])
        z,g=project(q,n,part,mid,a,up,width,f)
        h,j=project(v,b,part,mid,a,up,width,f)
        mask=(z>-1.e4)&(h>-1.e4)
        quality=np.minimum(1.,length(g[...,:3]-j[...,:3])/.22)
        importance=np.maximum(g[...,3],j[...,3])
        value=((.4+.6*quality)*importance*mask).sum()
        if value>score:
            score=value
            axis=(a,up)
    return axis
def get_frame(p,edit,row):
    allv=np.arange(p.n)
    block=Poses(p,allv)
    q,n,R=block.transform(np.array([row]))
    q=q[0].astype(float);n=n[0].astype(float);R=R[0].astype(float)
    v=q.copy();b=n.copy()
    w=p.F[row]
    ids=edit.ids
    v[ids]+=np.einsum('vij,vj->vi',R[ids],(w@edit.d.reshape(len(w),-1)).reshape(len(ids),3))
    raw=p.normal[ids]+(p.weights[row]@p.shade[:,ids].reshape(len(p.shade),-1)).reshape(len(ids),3)
    raw+=(w@edit.dn.reshape(len(w),-1)).reshape(len(ids),3)
    b[ids]=norm(np.einsum('vij,vj->vi',R[ids],raw))
    return q,n,v,b
def label(im,text,scale=.52):
    image=im.copy()
    cv2.rectangle(image,(0,0),(image.shape[1],30),(27,25,22),-1)
    cv2.putText(image,text,(9,21),cv2.FONT_HERSHEY_SIMPLEX,scale,(227,226,221),1,cv2.LINE_AA)
    return image
def local(p,edit,idx,row,mm=18.,px=322):
    g=clusters(p)[idx]
    select=p.iv[g][p.rows[g]==row]
    q,n,v,b=get_frame(p,edit,row)
    focus=np.zeros(p.n)
    if len(select):
        hot=np.unique(select)
        focus[hot]=1.
        mid=np.mean(q[hot],axis=0)
    else:
        base=np.unique(p.iv[g]);dist=neighbors(p.n,p.f,base,3)
        delta=length(v-q)*(dist<=3)
        hot=np.where(delta>=delta.max()*.78)[0]
        focus[hot]=1.
        mid=q[hot].mean(0)
    response=length(v-q)+length(n-b)
    response=response/max(1.e-6,response[hot].max())
    response=np.clip(response,0.,1.)
    axis,up=camera(q,v,n,b,focus,response,mid,mm,p.f)
    shade=np.zeros(len(p.f))
    a=render(q,n,p.f,shade,mid,axis,up,mm,px,2)
    d=render(v,b,p.f,shade,mid,axis,up,mm,px,2)
    hand=q[p.mask>.18]
    center=(np.min(hand,axis=0)+np.max(hand,axis=0))*.5
    full=render(v,b,p.f,shade,center,axis,up,235.,px,2)
    small=render(v,b,p.f,shade,mid,axis,up,2.5*mm,px,2)
    part='Mr' if p.actor==PAIR[0] else 'Ms'
    title=part+'  '+p.side.lower()+'    '+str(row)
    views=[label(full,title),label(small,'Revised   '+str(round(mm*2.5,1))+' mm'),
           label(a,'Source   '+str(mm)+' mm'),label(d,'Revised   '+str(mm)+' mm')]
    print(p.name,idx,row,'region',np.round(p.b[hot].mean(0),2),
          'max change',round(float(length(v[hot]-q[hot]).max()),4),'mean gray shift',round(float(np.abs(a.astype(float)-d).mean()),3),flush=True)
    return np.hstack(views)
def inspect(actor,tag,px=320):
    plates=[]
    for side in SIDES:
        p=read(actor,side)
        edit=packed(p,tag)
        g=clusters(p)
        baseline=np.load(OUT/f'{p.name}-base-raw.npz')['stats']
        for idx,group in enumerate(g):
            row=np.bincount(p.rows[group]).argmax()
            plates.append(local(p,edit,idx,row,17 if idx in (0,1)else 20,px))
            if actor=='mr-color' and ((side=='Left' and idx==0)or(side=='Right' and idx==3)):
                low=baseline[:,idx,0].argmin()
                if low!=row:plates.append(local(p,edit,idx,low,13,px))
        if len(p.extra_iv):plates.append(local(marked(p,True),edit,0,18695,26.,px))
        drift=np.load(OUT/f'{p.name}-{tag}-drift.npz')['motion']
        row=drift.argmax()
        q,_,v,_=get_frame(p,edit,row)
        parent=np.argmax([np.max(length(q[np.unique(p.iv[x])]-v[np.unique(p.iv[x])]))for x in g])
        plates.append(local(p,edit,parent,row,27.,px))
        del p
        gc.collect()
    target=OUT/f'{actor}-{tag}-clay.png'
    cv2.imwrite(str(target),np.vstack(plates))
    print(target,flush=True)

if __name__=='__main__':
    parser=select_arguments()
    parser.add_argument('label')
    parser.add_argument('--px',type=int,default=286)
    args=parser.parse_args()
    for actor in args.who:inspect(actor,args.label,args.px)
