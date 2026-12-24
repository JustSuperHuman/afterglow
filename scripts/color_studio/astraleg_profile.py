"""Profile a skinned silhouette in true joint coordinates."""
from astraleg_views import *
from astraleg_audit import load
from domain import Patch
from section import project

def run(a,side,slug,angle):
    s=1 if side=='Left' else -1
    p=Patch(a,'Knee',side)
    poses=samples(a)
    m,w=poses[slug]
    B,R,A=project(a,p,m[None])
    mesh=Skin(a,p.ix,normals=False)
    v=to_np(mesh.evaluate(m[None],w[None],False)[0])[0]*1000.
    loc=(v-B[0])@R[0]
    mid=B[0]+[0.,31.,0.]
    az,el=np.deg2rad([angle*s,14.])
    view=np.asarray([np.sin(az)*np.cos(el),np.sin(el),np.cos(az)*np.cos(el)])
    right=norm(np.cross([0.,1.,0.],view))
    top=norm(np.cross(view,right))
    q=(v-mid)@np.stack([s*right,top,view],axis=1)
    q[:,:2]/=1.-q[:,2:]/(429.*101/36.)
    rows=np.where((q[:,1]>-44.)&(q[:,1]<-4.)&(q[:,0]<-34.))[0]
    rows=rows[np.argsort(q[rows,1])]
    print(a.who,side,slug,angle,'knee angle',A.round(1),' screen x vector',(s*right@R[0]).round(3))
    print('         material xyz    screen xyw     joint XYZ')
    for row in rows:
        near=rows[np.abs(q[rows,1]-q[row,1])<3.]
        if q[row,0]>q[near,0].min()+.88:continue
        print('%8d'%p.ix[row],*(('%5.1f'%x)for x in np.r_[p.p[row],q[row],loc[row]]))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--who',choices=PAIR,default=PAIR[1])
    p.add_argument('--side',choices=SIDES,default='Left')
    p.add_argument('--slugs',nargs='+',default=['squat55'])
    p.add_argument('--angles',type=float,nargs='+',default=[56.])
    opt=p.parse_args()
    a=ready(opt.who,SOURCES[opt.who])
    load(a,opt.tag,opt.side)
    for slug in opt.slugs:
        for angle in opt.angles:run(a,opt.side,slug,angle)
