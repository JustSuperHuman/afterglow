"""Rotating several adjacent surfaces under the same clay lighting as the hinge study."""
from studio import *
from clay import render,vertex_normals
from bend_view import ready
import cv2,torch,argparse

study={
 'shoulder':('Arm',.482,['curl','squat','row','press','arnold'],[21,84,142]),
 'hip':('UpLeg',.694,['squat:26','squat','lunge','switch','deadlift'],[24,75,134]),
 'ankle':('Foot',.358,['squat:26','squat','lunge','switch','deadlift'],[24,75,132]),
 'wrist':('Hand',.321,['curl','squat','wide','row','press'],[28,90,150])}

def plate(a,side,group,n,runtime,cap='show120',strikes=False):
    sign=1 if side=='Left'else -1
    bone,width,moves,angles=study[group]
    bone=side+bone
    if cap!='show120':
        if group=='hip':
            moves=['squat:34','squat','lunge','switch',('deadlift:0' if a.who==PAIR[1] else 'row:0')]
            angles=[10,73,126]
        elif group=='shoulder':
            moves=['squat','lunge','switch','row:0','press']if a.who==PAIR[0] else ['squat','wide:0','switch','arnold','deadlift:0']
        elif group=='ankle':
            moves=['squat:26','squat','lunge','switch:35','switch']
        elif group=='wrist':
            moves=['squat','lunge','switch','row:60','press']if a.who==PAIR[0]else ['squat','wide:0','switch','arnold','deadlift:0']
    use=[]
    for slug in [moves[0]+':0' if ':'not in moves[0]else moves[0].split(':')[0]+':0',*moves]:
        which,step=(slug.split(':')+['60'])[:2]
        use.append(np.load(W/'perform'/cap/a.who/(which+'.npz'))['mat'][int(step)])
    a.m=np.array(use);a.set_weights()
    x,y,z=a.p.T;u=x*sign
    if group=='ankle':keep=(u>0)&(y<.44)
    elif group=='wrist':keep=u>a.hand-.26
    elif group=='hip':keep=(y>a.knee+.014)&(y<a.hh-.114)
    else:keep=(y>a.hh-.383)&(u>-.14)&(u<a.elbow-.061)
    ids=np.flatnonzero(keep)
    lut=np.zeros(len(a.p),int);lut[ids]=np.arange(len(ids))
    f=lut[a.f[keep[a.f].all(1)]]
    V,N=Skin(a,ids,normals=runtime).evaluate(a.m,a.coefs,runtime)
    body=position(a.m,a.jp)
    if strikes:
        from collision import Surface
        surf=Surface(a.p[ids],f)
    rows=[[]for az in angles]
    for i,slug in enumerate(['rest',*moves]):
        q=to_np(V[i])
        overlay=np.zeros(len(f))
        if strikes:
            e,h=surf.pairs(q)
            if len(e):
                hit=np.unique(np.c_[e,h])
                incident=np.isin(f,hit)
                overlay[incident.any(1)]=.65
                overlay[incident.all(1)]=1.
        sn=to_np(N[i]) if runtime else vertex_normals(q,f)
        ctr=body[i,a.idx[bone]]
        if group=='ankle':
            tip=body[i,a.idx[side+'ToeBase']]
            ctr=.72*ctr+.28*tip+np.array([0,.029,0])
        elif group=='wrist':
            ctr=.70*ctr+.30*body[i,a.idx[side+'HandMiddle1']]
        elif group=='hip':
            ctr=ctr+[0,.032,0.]
        for j,az in enumerate(angles):
            phi=np.radians(az)
            axis=norm(np.array([sign*np.sin(phi),.097,np.cos(phi)]))
            up=np.array([0,1.,0])
            view=render(q,sn,f,overlay,ctr,axis,up,width,n)
            cv2.putText(view,slug,(7,20),cv2.FONT_HERSHEY_DUPLEX,.45,(88,218,255),1,cv2.LINE_AA)
            rows[j].append(view)
    return np.vstack([np.hstack(r) for r in rows])

def main(opt):
    for who in ([opt.who] if opt.who else PAIR):
        a=ready(who,opt.tag)
        for group in opt.groups:
            v=plate(a,opt.side,group,opt.size,opt.shaded,opt.cap,opt.strikes)
            dest=W/'review'/f'{who}-{opt.suffix or opt.tag}-{group}.jpg'
            assert cv2.imwrite(str(dest),v,[cv2.IMWRITE_JPEG_QUALITY,96])
            print(dest.name,flush=True)
        del a
if __name__=='__main__':
    torch.set_num_threads(5)
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--suffix')
    p.add_argument('--cap',default='show120')
    p.add_argument('--strikes',action='store_true')
    p.add_argument('--groups',nargs='+',default=list(study))
    p.add_argument('--size',type=int,default=285)
    p.add_argument('--side',choices=SIDES,default='Left')
    p.add_argument('--shaded',action='store_true')
    p.add_argument('--who',choices=PAIR)
    main(p.parse_args())
