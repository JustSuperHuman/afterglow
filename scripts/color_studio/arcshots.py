"""Full and local inspection from fixed skeletal reference frames.
Highlight the two contacting areas. The edge/face test is performed on the
welded surface and does not use a projection of the silhouettes.
"""
from clearance import *
from bend_view import ready
from clay import render,vertex_normals
import cv2,json

def shot(a,mm,w,region_key,side=1,px=310,draw=False):
    arm=region_key=='Shoulder'
    anchor='Spine2' if arm else 'Hips'
    m=a.canonical(mm,anchor)
    ids,f=region(a,region_key,side)
    surf=Surface(a.p[ids],f)
    # Include the adjoining bone, torso and clothing in the photograph.
    x,y,z=a.p.T
    use=(a.first>=a.offsets[1])&(a.first<a.offsets[4])
    if arm:use&=y>a.hh-.427
    else:use&=(y>a.hy-.443)&(y<a.hy+.304)
    use[ids]=True
    ix=np.where(use)[0]
    remap=np.full(len(use),-1);remap[ix]=np.arange(len(ix))
    tris=remap[a.f[use[a.f].all(1)]]
    skin=Skin(a,ix)
    vert,normal=skin.evaluate(m,w)
    v,n=to_np(vert),to_np(normal)
    out=[]
    for i in range(len(m)):
        e,t=surf.pairs(v[i,remap[ids]])
        e,t=remap[ids[e]],remap[ids[t]]
        val=np.zeros(len(ix),'f')
        val[e]=-1.;val[t]=1.
        affected=np.where(val!=0.)[0]
        if len(e):
            mid=v[i,affected].mean(0)
            delta=a.p[ix[e]].mean(1)-a.p[ix[t]].mean(1)
            extent=np.linalg.norm(delta,axis=1)*1000.
            ranges=np.percentile(extent,[0,50,100]).round(1)
        else:
            mid=a.head(('Left'if side==1 else 'Right')+('Arm'if arm else'UpLeg'))
            ranges=np.zeros(3)
        right='Left' if side==1 else 'Right'
        print(a.who,region_key,i,len(e),'span mm',ranges,'zone',(mid*1000.).round(),flush=True)
        col=val[tris].mean(-1) if draw else np.zeros(len(tris),'f')
        joint=a.head(right+'Arm') if arm else a.head('Hips')
        up=np.array([0.,1.,0.])
        images=[]
        for point,axis,span in [(joint,[side*.3,.21,.96],.85),(mid,[side,.32,.1],.43),(mid,[side*.25,-.66,-.97],.46)]:
            images.append(render(v[i],n[i],tris,col,point,np.asarray(axis),up,span,px,aa=1))
        out.append(np.hstack(images))
    return np.vstack(out)

def run(opt):
    set_num_threads(4);torch.set_num_threads(3)
    a=ready(opt.who,opt.tag)
    m,w,labels=bank(a,'palm2')
    samples=[labels.index(v) if '/'in v else int(v) for v in opt.rows]
    out=shot(a,m[samples],w[samples],opt.group,1 if opt.side=='Left'else -1,opt.px,True)
    cv2.imwrite(str(W/'review'/f'{opt.name}.png'),out)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('who')
    p.add_argument('group')
    p.add_argument('name')
    p.add_argument('rows',nargs='+')
    p.add_argument('--side',default='Left')
    p.add_argument('--px',type=int,default=268)
    run(p.parse_args())
