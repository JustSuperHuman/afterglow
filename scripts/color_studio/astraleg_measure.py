"""Sample cross-sections and floor contacts in material coordinates for the leg study."""
from astraleg_views import *
from domain import Patch
from section import project,section
from rig import control_names
from pose_bank import bank
from scipy.ndimage import gaussian_filter1d


def rings(a,side):
    ids,f=frame(a,side)
    pts=a.p[ids]*1000.
    s=1 if side=='Left' else -1
    pts[:,0]=(pts[:,0]-a.head(side+'Leg')[0]*1.e3)*s
    pts[:,2]-=a.head(side+'Leg')[2]*1.e3
    print(a.who,side,'h  x-in/out   z-back/front   peakX(back/front)    peakZ(in/out)')
    for h in [45,52,61,69,78,89,108,130,154,180,210,240,270,300,330,360,390,*range(410,580,10)]:
        points=section(pts,f,pts,1,h).reshape(-1,6)
        x,z=points[:,0],points[:,2]
        values=np.r_[x.min(),x.max(),z.min(),z.max(),x[z.argmin()],x[z.argmax()],z[x.argmin()],z[x.argmax()]]
        print('%3d'%h,' '.join('%4d'%round(v)for v in values))

def coverage(a,side):
    ids,f=frame(a,side)
    keys=sum((control_names(a,x,side) for x in ['Knee','Ankle','Toes']),[])
    cols=[a.names.index(k)for k in keys]
    x,y,z=(a.p[ids]*1000).T
    d=np.linalg.norm(a.morphs()[np.ix_(cols,ids)]*1000,axis=-1)
    print(a.who,side,'peak response by material band')
    cuts=[0,40,80,120,180,255,305,355,405,455,505,555,605]
    print(' '*30,*['%4d'%i for i in cuts[:-1]])
    for k,vec in zip(keys,d):
        print('%29s'%k,*['%4.1f'%vec[(y>=l)&(y<h)].max()for l,h in zip(cuts,cuts[1:])])
    print('clip ranges',side)
    for slug,m,w in clips(a):
        ch=w[:,cols[-8:]]
        deg=a.analyze(m,side)['knee']
        print('%10s'%slug,'K',np.percentile(deg,[0,100]).round(1),ch.min(0).round(2),ch.max(0).round(2))
    m,w,labels=bank(a,'pathTrialJ')
    print('pathTrialJ',w[:,cols[-8:]].min(0).round(2),w[:,cols[-8:]].max(0).round(2))

def floor_mask(a,ids,takes):
    """Minimum sole heights in the actual exercises, in mm."""
    v=Skin(a,ids,normals=False)
    minimum=np.full(len(ids),1.e5)
    for cap in takes:
        for slug,m,w in clips(a,cap):
            for j in range(0,len(m),20):
                h=to_np(v.evaluate(m[j:j+20],w[j:j+20],False)[0])[...,1]
                minimum=np.minimum(minimum,h.min(0)*1000)
    return minimum

def toe_floor(a,side):
    sign=1 if side=='Left'else -1
    ids=np.flatnonzero((a.p[:,0]*sign>0)&(a.p[:,1]<.060)&(a.first<a.offsets[4]))
    x,y,z=(a.p[ids]*1000.).T
    z=z-a.head(side+'ToeBase')[2]*1000.
    d=floor_mask(a,ids,[CAP[a.who]])
    print('sole distances in mm',a.who,side)
    for zi in range(-90,86,10):
        band=(z>=zi)&(z<zi+10)
        if not band.any():continue
        support=band&(d<2.)
        zhi=np.max(y[support]) if support.any() else 0.
        print('%4d'%zi,int(band.sum()),'support',int(support.sum()),'max y',round(zhi,1),'height',np.percentile(d[band],[0,5,50,100]).round(2))

def digital(a,side):
    from astraleg_sculpt import Leg
    b=Leg(a,side)
    p=np.stack([b.x,b.p[:,1],b.z],1)
    print(a.who,side,'ankle frame x,z / absolute y',b.foot.round(1),b.toe.round(1))
    for z in range(135,230,5):
        rows=section(p,b.f,p,2,z)[:,:,:2]
        order=np.argsort(rows[:,:,0].min(1))
        spans=[]
        for i in order:
            start,end=rows[i].min(0),rows[i].max(0)
            if not spans or start[0]>spans[-1][1][0]+.006:spans.append([start,end])
            else:
                prev=spans[-1]
                prev[0]=np.minimum(prev[0],start)
                prev[1]=np.maximum(prev[1],end)
        print('%4d'%z,' '.join('%d..%d h%d'%(round(s[0][0]),round(s[1][0]),round(s[1][1]))for s in spans))
    for x in (-17.,-9.,0.,10.,20.):
        sec=section(p,b.f,p,0,x)[:,:,:3]
        out=[]
        for y in range(55,141,5):
            use=sec[(sec[:,:,1].min(1)<y)&(sec[:,:,1].max(1)>=y)]
            i,j=use.transpose(1,0,2)
            z=i[:,2]+(y-i[:,1])*(j[:,2]-i[:,2])/(j[:,1]-i[:,1])
            out.append(z.max())
        print('ankle profile',x,np.round(out,1).tolist())

def flex_sections(a,side,folder):
    p=Patch(a,'Knee',side)
    pose=samples(a)
    keys=['bind','squat30','squat59','lunge59','switch59']
    m=np.stack([pose[k][0]for k in keys])
    w=np.stack([pose[k][1]for k in keys])
    mesh=Skin(a,p.ix,normals=False)
    v=to_np(mesh.evaluate(m,w,False)[0])*1.e3
    b,basis,ang=project(a,p,m)
    q=(v-b[:,None])@basis
    rest=q[0]
    from section import draw
    sheets=[]
    for k,y in [(0,-5.),(0,22.),(1,0.),(1,-27.)]:
        row=[]
        for i,z in enumerate(q):
            image=draw(z,p.faces,rest,k,y,374)
            row.append(caption(image,keys[i]+' / %d'%round(ang[i])))
        sheets.append(np.hstack(row))
    assert cv2.imwrite(str(folder/f'{a.who}-{side}-sections.png'),np.vstack(sheets))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag',default='legAstraBase',nargs='?')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--side',choices=SIDES,default='Left')
    p.add_argument('--modes',nargs='+',default=['rings','coverage','section'])
    opt=p.parse_args()
    out=BASE/opt.tag
    out.mkdir(exist_ok=True,parents=True)
    for who in ([opt.who] if opt.who else PAIR):
        a=ready(who,SOURCES[who] if opt.tag=='legAstraBase' else opt.tag)
        for mode in opt.modes:
            if mode=='rings':rings(a,opt.side)
            if mode=='coverage':coverage(a,opt.side)
            if mode=='section':flex_sections(a,opt.side,out)
            if mode=='floor':toe_floor(a,opt.side)
            if mode=='digital':digital(a,opt.side)
        del a
        gc.collect()
