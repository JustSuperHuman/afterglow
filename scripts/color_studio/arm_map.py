"""A material-coordinate plot for tracing the shoulder and biceps contour."""
from armhang import *
from clay import raster
def visual(a,q,f,xyz,angle,px=522):
    az=np.deg2rad(angle)
    axis=norm(np.array([np.sin(az),.01,np.cos(az)]))
    right=norm(np.cross([0.,1.,0.],axis))
    top=norm(np.cross(axis,right))
    center=np.array([.179,a.hh-.136,0.])
    mid=center.copy()
    form=render(q,vertex_normals(q,f),f,np.zeros(len(f),'f'),center,axis,np.array([0.,1.,0.]),.438,px,aa=2)
    v=(q-center)@np.stack([right,top,axis],1)*(px/.438)
    v[:,0]+=px/2.;v[:,1]=px/2-v[:,1]
    z,p=raster(v.astype('f'),f.astype('i'),xyz.astype('f'),np.zeros(len(f),'f'),px,px)
    ok=z>-5000
    x,y,w=p[...,:3].transpose(2,0,1)
    marker=np.zeros_like(form)
    for i,arc in enumerate([x,y,w]):
        a1=np.floor(arc/40.)
        cuts=(a1!=np.roll(a1,1,0))|(a1!=np.roll(a1,1,1))
        color=[(71,171,241),(124,210,179),(218,158,110)][i]
        marker[cuts&ok]=color
        marker[cuts&ok&(abs(arc)<8)]=(245,248,253)
    use=marker.max(2)>0
    form[use]=form[use]*.23+marker[use]*.77
    if angle==0:
        for yy in [0,25,46,69,89,105,130,154,185,213,250,275,305]:
            row=round((yy-136)*px/438+px/2)
            print(yy,'outer',round(np.flatnonzero(ok[row]).max()*438/px-40),'bind xy in mm')
            for xx in [110,135,155,175,195,210,232,250,270]:
                col=round((xx-179)*px/438+px/2)
                print(str(xx)+'='+('/'.join(map(str,np.rint(p[row,col,:3]).astype(int))) if ok[row,col] else '-'),end='  ')
            print()
    return form
def run(o):
    cv2.setNumThreads(2);torch.set_num_threads(3)
    a=ready(o.who,o.tag)
    m,w=select(a,[o.key],'pathTrialJ',o.cap)
    x,y,z=a.p.T
    mask=(a.first>=a.offsets[1])&(a.first<a.offsets[4])&(x>-.085)&(x<a.elbow+.14)&(y>a.hh-.494)
    ids=np.flatnonzero(mask)
    lut=np.full(len(x),-1);lut[ids]=np.arange(len(ids))
    f=lut[a.f[mask[a.f].all(1)]]
    q=to_np(Skin(a,ids,normals=False).evaluate(m,w,False)[0])[0]
    xyz=(a.p[ids]-a.head('LeftArm'))*1000.
    panels=[visual(a,q,f,xyz,az)for az in [0,52,93,153]]
    cv2.imwrite(str(W/'review'/(o.id+'.png')),np.vstack((np.hstack(panels[:2]),np.hstack(panels[2:]))))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('who','tag','cap','key','id'):p.add_argument(k)
    run(p.parse_args())
