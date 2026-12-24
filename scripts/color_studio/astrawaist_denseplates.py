"""Matched localized clay views, rendered by the CPU from the actual material."""
from astrawaist_denseverify import *
from clay import render,vertex_normals,raster
from studio import norm
import cv2
cv2.setNumThreads(1)
torch.set_num_threads(2)
set_num_threads(2)


def setup(a,t):
    use=(a.first>=a.offsets[1])&(a.first<a.offsets[4])
    ids,lut,tri,e=area(a,use)
    s=Skin(a,ids)
    t.loc=indices(lut[t.ix])
    t.pmat=tensor(t.p).flatten(1)
    t.nmat=tensor(t.n).flatten(1)
    return ids,lut,tri,s


def title(img,label):
    strip=np.zeros((21,img.shape[1],3),'B')+28
    cv2.putText(strip,label,(7,15),cv2.FONT_HERSHEY_SIMPLEX,.39,(230,230,230),1,cv2.LINE_AA)
    return np.concatenate([strip,img])


def angle(q,N,diff,tri,points,mid,prior,width,count):
    # Evaluate ordinary external views on the whole actor. Pick one showing
    # the actual area in question instead of the opposite limb in front.
    u,v,w=tri.T
    vertex=np.zeros(len(q),bool);vertex[points]=True
    close=np.linalg.norm(q[tri].mean(1)-mid,axis=1)
    affected=vertex[tri].any(1)
    geom=norm(np.cross(q[v]-q[u],q[w]-q[u]))
    shade=norm(N[u]+N[v]+N[w])
    cosine=np.einsum('ij,ij->i',geom,shade)
    weight=affected*1.+(close<46.)*(.05+.26*np.linalg.norm(diff[tri].mean(1),axis=1)+
                            .48*(cosine<.47)+5.1*(cosine<0.))
    weight=weight.astype('f')
    scale=136
    relative=((q-mid)*scale/width).astype('f')
    directions=[prior]
    for i in range(count):
        y=1.86*((i+.5)/count-.5)
        r=np.sqrt(1.-y*y)
        a=2.39996323*i
        directions.append(np.array([r*np.sin(a),y,r*np.cos(a)]))
    choices=[]
    for direction in directions:
        similarity=direction@prior
        if similarity<-.22 or abs(direction[1])>.865:continue
        top=np.array([0.,1.,0.])
        right=norm(np.cross(top,direction))
        basis=np.array([right,-np.cross(direction,right),direction],dtype='f').T
        xyz=relative@basis
        xyz[:,:2]+=scale*.5
        _,image=raster(xyz,tri,np.zeros_like(q),weight,scale,scale)
        value=image[...,3].sum()*(.84+.16*similarity)
        choices.append((value,direction))
    return max(choices,key=lambda entry:entry[0])[1]


def plates(o):
    a=ready(o.who,o.reference or BASE[o.who])
    r=Reader(a,o.timeline)
    t=stacked(a,o.layer)
    ids,lut,tri,s=setup(a,t)
    d=archive(path(a.who,o.focus,'library-new.npz') if o.focus else path(a.who))
    keys=o.rows
    m,c=read(a,r,keys)
    Q0,N0,Q,N=[to_np(x) for x in skin_eval(s,m,c,t)]
    if o.material:
        i,j=a.edges.T
        L=np.linalg.norm(a.p[i]-a.p[j],axis=1)*1000.
        graph=sparse.csr_matrix((L,(i,j)),shape=(len(a.p),)*2)
        graph+=graph.T
    sheets=[]
    for j,row in enumerate(keys):
        hot=d['rows']==row
        if o.point:
            base=a.p[ids]*1000.
            dist=np.linalg.norm(base-np.asarray(o.point),axis=1)
            points=np.argsort(dist)[:24]
            baseline=base[points].mean(0)
            mid=Q0[j,points].mean(0)
            outward=N0[j,points].mean(0)
        elif hot.any():
            cand=np.where(hot&(d['bound']<=o.cap))[0]
            if not len(cand):cand=np.where(hot)[0]
            ids0=np.bincount(d['cc'][cand]).argmax()
            cand=cand[d['cc'][cand]==ids0]
            points=np.unique(lut[d['iv'][cand]])
            points=points[points>=0]
            baseline=a.p[ids[points]].mean(0)*1000.
            mid=Q0[j,points].mean(0)
            outward=N0[j,points].mean(0)
        else:
            turn=np.linalg.norm(Q[j]-Q0[j],axis=-1)
            center=turn.argmax()
            points=np.array([center])
            baseline=a.p[ids[center]]*1000.
            mid=Q0[j,center]
            outward=N0[j,center]
        x,y,z=baseline
        if o.view is not None:axis=norm(np.array(o.view))
        else:
            if abs(x)>94.:primary=np.array([1.*np.sign(x),-.08,.73])
            elif z<a.head('Hips')[2]*1000.-34.:primary=np.array([.23*np.sign(x),-.32,-1.])
            else:primary=np.array([-.12*np.sign(x),-.53,1.])
            axis=norm(primary*.68+outward*.72)
        if o.auto:axis=angle(Q0[j],N0[j],Q[j]-Q0[j],tri.astype('i'),points,mid,axis,o.width,o.auto)
        v=np.array([0.,1.,0.])
        if abs(axis[1])>.96:v=np.array([0.,.6,.5])
        cells=[]
        masked=tri
        if o.material:
            D=dijkstra(graph,indices=ids[points],min_only=True,limit=o.material)
            masked=tri[np.isfinite(D[ids[tri]]).all(1)]
        view=[(Q0[j],N0[j],'Before'),(Q[j],N[j],'After')]
        for q,n,label in view:
            local=masked
            if o.clip:
                hit=np.linalg.norm(Q0[j]-mid,axis=1)
                local=local[(hit[local]<o.clip).all(1)]
            color=np.zeros(len(local),np.float32)
            if o.diagnose:
                u,b,k=local.T
                cc=norm(np.cross(q[b]-q[u],q[k]-q[u]))
                smooth=norm(n[u]+n[b]+n[k])
                align=np.einsum('ij,ij->i',cc,smooth)
                color[align<.34]=-.55
                color[align<0.]=1.
            shade=n if o.custom else vertex_normals(q,local)
            img=render(q,shade,local,color,mid,axis,v,o.width,px=o.px,aa=o.aa)
            cells.append(title(img,label+'  '+r.name(row)+'   '+str(row)))
        print(row,np.rint(baseline),np.round(axis,2),flush=True)
        sheets.append(np.concatenate(cells,1))
    while len(sheets)%o.columns:sheets.append(sheets[-1]*0)
    grid=np.concatenate([np.concatenate(sheets[j:j+o.columns],1) for j in range(0,len(sheets),o.columns)])
    file=path(a.who,o.tag,'clay.png')
    assert cv2.imwrite(str(file),grid)
    print(file,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('--layer',required=True,nargs='+')
    ap.add_argument('--timeline',default='set100')
    ap.add_argument('--reference')
    ap.add_argument('--focus')
    ap.add_argument('--point',type=float,nargs=3)
    ap.add_argument('--who',default='ms-color',choices=PAIR)
    ap.add_argument('--rows',required=True,nargs='+',type=int)
    ap.add_argument('--custom',action='store_true')
    ap.add_argument('--diagnose',action='store_true')
    ap.add_argument('--view',nargs=3,type=float)
    ap.add_argument('--cap',type=float,default=90.)
    ap.add_argument('--clip',type=float,default=0.)
    ap.add_argument('--material',type=float,default=0.)
    ap.add_argument('--auto',type=int,default=0)
    ap.add_argument('--width',type=float,default=215.)
    ap.add_argument('--columns',type=int,default=2)
    ap.add_argument('--px',type=int,default=340)
    ap.add_argument('--aa',type=int,default=1)
    plates(ap.parse_args())
