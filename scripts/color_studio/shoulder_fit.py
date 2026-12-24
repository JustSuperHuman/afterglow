"""Study the residual contact of a retargeted arm with its ribcage."""
from elastic import *
from clay import render,vertex_normals
import cv2

def anchors(a,m,side):
    s=1 if side=='Left' else -1
    head=position(m,a.jp)
    center=head[:,a.idx['Spine2']]
    A,E,H=[head[:,a.idx[side+t]] for t in ['Arm','ForeArm','Hand']]
    return center,A,E,H

def show(a,p,m,w,labels,rows,name,side,n):
    ids=p.ix;f=p.faces
    surf=Surface(p.p,f)
    q=current(a,p,m[rows],w[rows])*.001
    center,A,E,H=anchors(a,m[rows],side)
    sign=1 if side=='Left' else -1
    lines=[]
    for j,r in enumerate(rows):
        e,h=surf.pairs(q[j])
        tag=labels[r].replace('test/holdout','clip').replace('secondary/','')
        color=np.zeros(len(f))
        if len(e):
            hit=np.unique(np.c_[e,h])
            color[np.isin(f,hit).any(-1)]=.96
        N=vertex_normals(q[j],f)
        print(tag,'shoulder',np.round(A[j]*1000).astype(int),'elbow',np.round(E[j]*1000).astype(int),'pair',len(e),flush=True)
        views=[]
        for az in (17.,97.,157.):
            phi=np.deg2rad(az)
            axis=norm(np.array([sign*np.sin(phi),.12,np.cos(phi)]))
            mid=.63*A[j]+.37*E[j]
            im=render(q[j],N,f,color,mid,axis,np.array([0.,1.,0.]),.589,n)
            cv2.putText(im,tag,(5,18),cv2.FONT_HERSHEY_DUPLEX,.43,(88,218,255),1,cv2.LINE_AA)
            views.append(im)
        lines.append(np.hstack(views))
    file=W/'review'/f'{a.who}-{name}-{side}.jpg'
    assert cv2.imwrite(str(file),np.vstack(lines),[cv2.IMWRITE_JPEG_QUALITY,96])

def cases(a,side,m,w,labels,opt):
    fp=W/'metrics'/f'{a.who}-{opt.tag}-{opt.movie}-study-Shoulder-Left-5.json'
    data=json.loads(fp.read_text())['areas'][side+'Shoulder']['contacts']
    entry=[v for k,v in data.items()if k.startswith(('test/holdout','secondary/capture'))]
    selected=[]
    for category,r in [(lambda v:v['span']>150.,4),(lambda v:v['span']<=150.,2)]:
        group=sorted([v for v in entry if category(v)],key=lambda v:-v['count'])
        if not group:continue
        i=np.array([v['row'] for v in group])
        X=m[i,a.idx[side+'Arm'],:3,:3].reshape(len(i),9)
        keys=[0]
        d=np.full(len(i),1.e10)
        for _ in range(min(r,len(i))-1):
            d=np.minimum(d,((X-X[keys[-1]])**2).sum(1))
            z=d/np.arange(1,len(i)+1)**.53
            if z.max()<.0005:break
            keys.append(z.argmax())
        selected.extend(i[keys])
    return np.array(selected,int)
def main(opt):
    torch.set_num_threads(4);set_num_threads(8)
    for who in ([opt.who]if opt.who else PAIR):
        a=ready(who,opt.tag)
        m,w,labels=bank(a,opt.movie)
        m=a.canonical(m,'Spine2')
        for side in opt.sides:
            chosen=cases(a,side,m,w,labels,opt)
            if not len(chosen):continue
            ids,f=region(a,'Arm',1 if side=='Left'else -1)
            class P:pass
            p=P();p.ix=ids;p.faces=f;p.p=a.p[ids]*1000
            show(a,p,m,w,labels,chosen,opt.tag,side,opt.size)
        del a
if __name__=='__main__':
    ag=argparse.ArgumentParser()
    ag.add_argument('tag')
    ag.add_argument('--who',choices=PAIR)
    ag.add_argument('--sides',nargs='+',default=SIDES)
    ag.add_argument('--movie',default='palm1')
    ag.add_argument('--size',type=int,default=253)
    main(ag.parse_args())

