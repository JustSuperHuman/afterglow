"""Localize surface creases on the outer raised hip and compare each waist layer."""
from legAstraReachCheck import *
from step_reach import apply as swing
from stride_space import read as read_line
from scipy import sparse
from scipy.spatial import cKDTree
from rig import control_names

POSES=[60752,61052,61024,62522,62549]


def air_pose(a,r,rows):
    m,c=motion(a,r,rows)
    line=read_line(a,'line160')
    alt=swing(a,m,line['swing'])
    settings={k:a.profile[k]for k in ('bendPlane','Thigh','Calf')if k in a.profile}
    alt=helper_rotations(a,alt,settings,groups=['Thigh','Calf'])
    coeff=np.stack([a.weights(j)for j in alt])
    return m,c,alt,coeff


def center(a,side,depth=.29):
    sign=1. if side=='Left'else -1.
    ids=np.flatnonzero((a.first>=a.offsets[1])&(a.first<a.offsets[4])&
                       (a.p[:,0]*sign>-.062)&(abs(a.p[:,1]-a.hy)<depth))
    lut,f=graph(a,ids)
    e=a.edges[(lut[a.edges]>=0).all(1)]
    e=lut[e]
    p=a.p[ids]*1000.
    ref=(p-[0.,a.hy*1.e3,0.])*[sign,1.,1.]
    return NS(ids=ids,lut=lut,faces=f,edges=e,sign=sign,bind=p,local=ref)


def coat(a,p,c,tag):
    out=np.zeros((len(c),len(p.ids),3),'f')
    n=out.copy()
    folder=W/'work'/tag/a.who
    if tag=='waistAstraDenseFold28'and a.who!='ms-color':return out,n
    for part in folder.glob('waistAstraDense*-Crease.npz'):
        if tag!='high152'and not part.name.startswith(tag):continue
        d=dict(np.load(part))
        v=p.lut[a.welded[d['rawIndex']]]
        use=v>=0
        cols=[a.names.index(k)for k in d['names']]
        for target,field in [(out,'p'),(n,'n')]:
            target[:,v[use]]+=np.einsum('ab,bcd->acd',c[:,cols],d[field][:,use],optimize=True)
    return out,n


def pairs(f):
    adj=np.concatenate([np.sort(f[:,[j,(j+1)%3]],axis=1)for j in range(3)])
    h=np.lexsort(adj.T)
    mid=np.flatnonzero((adj[h[1:]]==adj[h[:-1]]).all(1))
    return adj[h[mid]],np.column_stack([h[mid],h[mid+1]])%len(f)


def angle(vals):
    u,v=vals[...,0,:],vals[...,1,:]
    return np.rad2deg(np.arccos((u*v).sum(-1).clip(-1.,1.)))


def face_normals(x,f):
    v=x[...,f,:]
    return norm(np.cross(v[...,1,:]-v[...,0,:],v[...,2,:]-v[...,0,:]))


def posed(a,p,side,m,c,y,u):
    live=Live(a,p.ids,normals=True)
    def pose(m,c):
        q,M=live.pose(m,c,maps=True)
        z=live.pose(m,c)[1]
        return q*1.e3,M,z
    src,_,ns=pose(m,c)
    dst,R,nd=pose(y,u)
    V,N=coat(a,p,u,'high152')
    A,B=coat(a,p,u,'waistAstraDenseFold28')
    rotate=lambda v:np.einsum('...ij,...j->...i',R,v)
    bare=pose(y,0.*u)[0]
    dim=dst-rotate(V)*1.e3
    fold=dst+rotate(A)*1.e3
    return NS(src=src,dst=dst,ns=ns,nd=nd,R=R,raw=bare,dim=dim,fold=fold,
              v=V*1.e3,n=N,add=A*1.e3,b=B,live=live)


def cameras(a,m,side):
    cent=anchors(a,m,side)
    out=[]
    for i in range(len(m)):
        hip=cent['hip'][i]
        lat,up,fw=cent['basis'][i]
        profile=norm(.93*lat+.31*fw+.21*up)
        diagonal=norm(.84*lat-.51*fw+.18*up)
        mid=hip+up*42.+lat*40.-fw*28.
        out.append((mid,profile,diagonal,up))
    return out


def label(x,str0):
    return cv2.putText(x,str0,(9,23),cv2.FONT_HERSHEY_DUPLEX,.49,(232,232,232),1,cv2.LINE_AA)


def image(p,x,n,mid,cam,up,width,opt,col=None):
    return render(x,n,p.faces,np.zeros(len(p.faces))if col is None else col,mid,cam,up,width,opt.size,aa=opt.aa)


def tile(p,x,title,mid,cam,up,opt,n=None,col=None):
    if n is None:n=vertex_normals(x,p.faces)
    q=image(p,x,n,mid,cam,up,opt.width,opt,col)
    return label(q,title)


def strongest(p,examples):
    edges,faces=pairs(p.faces)
    m=p.local[edges].mean(1)
    mask=(m[:,0]>72.)&(m[:,1]>-106.)&(m[:,1]<132.)&(m[:,2]<44.)
    idx=np.flatnonzero(mask)
    angles=[]
    for x in examples:
        z=face_normals(x,p.faces)
        angles.append(angle(z[faces[idx]]))
    return edges[idx],m[idx],np.array(angles)


def inspect(a,r,opt,side,rows):
    m,c,y,u=air_pose(a,r,rows)
    p=center(a,side)
    q=posed(a,p,side,m,c,y,u)
    cams=cameras(a,y,side)
    output=path(opt.out,a.who)
    components=[]
    panels=[]
    for j,row in enumerate(rows):
        ex=[p.bind,q.raw[j],q.src[j],q.dim[j],q.dst[j],q.fold[j]]
        edges,pos,ang=strongest(p,ex)
        hot=np.argsort(-ang[4])
        t=hot[:36]
        vids=np.unique(edges[t])
        line=norm1(q.v[j])
        add=norm1(q.add[j])
        print(a.who,side,row,'peak degrees across edge in bind, bare, pre-swing, without waist line, full, plus Fold28')
        print('   max',ang.max(1).round(1),'p99',np.percentile(ang,99,axis=1).round(1),'counts >35',(ang>35).sum(1))
        print('   36 worst edges bounds',pos[t].min(0).round(2),pos[t].max(0).round(2),
              'moved by line,future',[(int((v[vids]>.001).sum()),round(float(v[vids].max()),3))for v in (line,add)],flush=True)
        for i in t[:4]:print('  ',a.first[p.ids[edges[i]]],np.round(pos[i],1),np.round(ang[:,i],1))
        components.append(dict(row=int(row),ids=a.first[p.ids[vids]].tolist(),xyz=p.local[vids].round(1).tolist(),
                      profile=ang[:,t].round(2).tolist()))
        mid,profile,diagonal,up=cams[j]
        cam=profile if opt.cam=='profile'else diagonal
        body=np.zeros(len(p.faces))
        high=ang[4]>28.
        body[np.isin(p.faces,np.unique(edges[high])).any(1)]=.84
        columns=[tile(p,q.src[j],str(int(row))+' source',mid,cam,up,opt),
                 tile(p,q.dst[j],'After swing',mid,cam,up,opt),
                 tile(p,q.dst[j],'Authored normals',mid,cam,up,opt,n=q.nd[j]),
                 tile(p,q.dim[j],'Without Line layer',mid,cam,up,opt),
                 tile(p,q.raw[j],'Skinning only',mid,cam,up,opt)]
        if a.who=='ms-color':columns.append(tile(p,q.fold[j],'Plus Fold28',mid,cam,up,opt))
        columns.append(tile(p,q.dst[j],'Sharp edges',mid,cam,up,opt,col=body))
        panels.append(np.hstack(columns))
    filename='legAstraReachFan'+side
    (output/(filename+'.json')).write_text(json.dumps(components,indent=2))
    assert cv2.imwrite(str(output/(filename+'.png')),np.vstack(panels))


def parser():
    p=argparse.ArgumentParser()
    p.add_argument('--who',nargs='+',default=['ms-color','mr-color'])
    p.add_argument('--out',default='Fan')
    p.add_argument('--bank',default='set145')
    p.add_argument('--base',default='raised152')
    p.add_argument('--side',default='Right')
    p.add_argument('--size',type=int,default=276)
    p.add_argument('--width',type=float,default=412.)
    p.add_argument('--cam',default='profile')
    p.add_argument('--aa',type=int,default=1)
    p.add_argument('--rows',nargs='+',type=int,default=[60752,61052,62549])
    return p


if __name__=='__main__':
    opt=parser().parse_args()
    for who in opt.who:
        a=ready(who,opt.base)
        r=Reader(a,opt.bank)
        inspect(a,r,opt,opt.side,np.array(opt.rows))
        del a,r
        gc.collect()
