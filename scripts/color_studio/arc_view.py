"""Display hinged surfaces in their own moving planes during real exercise poses."""
from studio import *
from movement import course
from motion import helper_rotations
from clay import vertex_normals,render
from bend_view import ready
import cv2, argparse, torch

def joints(a,group,side):
    knee=group=='Knee'
    sign=1 if side=='Left' else -1
    if knee:
        names=('UpLeg','Leg','Foot')
        span=.466
        use=(a.p[:,1]<a.knee+.365)&(a.p[:,1]>a.knee-.359)&(a.p[:,0]*sign>.004)
    else:
        names=('Arm','ForeArm','Hand')
        span=.338
        use=(a.p[:,0]*sign>a.elbow-.239)&(a.p[:,0]*sign<a.elbow+.232)
    return [a.idx[side+b]for b in names],span,use

def actual(a,group,side,names=None,frames=91,all_reps=False):
    knee=group=='Knee'
    slugs=names or (['squat','lunge','twist','deadlift'] if knee else ['curl','wide','press','row','arnold','squat'])
    mats=[];labels=[]
    for slug in slugs:
        m,gear,meta=course(a,slug,frames)
        measure=a.analyze(m,side)[group.lower()]
        if all_reps:
            ids=np.arange(len(m))
        elif len(slugs)>1:
            ids=[int(measure.argmax())]
        else:
            first,last=int(measure.argmin()),int(measure.argmax())
            start,end=(0,last) if last>frames*.25 else (last,first)
            ids=np.linspace(start,end,6).round().astype(int)
        labels.extend(f'{slug} {int(round(measure[i]))}' for i in ids)
        mats.append(m[ids])
    return np.concatenate(mats),labels

def plates(who,tags,side='Left',part='both',suffix='act',px=296,slugs=None,offset=0,normals=False):
    rows={'Knee':[],'Elbow':[]}
    for tag in tags:
        a=ready(who,tag)
        sign=1 if side=='Left' else -1
        for group in rows:
            if part!='both' and part!=group:continue
            idx,width,use=joints(a,group,side)
            m,desc=actual(a,group,side,slugs)
            if a.profile:m=helper_rotations(a,m,a.profile)
            coefs=np.stack([a.weights(t) for t in m])
            ids=np.flatnonzero(use)
            lut=np.empty(len(a.p),int);lut[ids]=np.arange(len(ids))
            f=lut[a.f[use[a.f].all(1)]]
            v,n=Skin(a,ids,normals=normals).evaluate(m,coefs,normals)
            views=[]
            for j,q in enumerate(to_np(v)):
                h=position(m[j],a.jp)
                A,B,C=h[idx]
                p,s=norm(A-B),norm(C-B)
                toward=norm(p+s); up=norm(p-s)
                across=norm(np.cross(up,toward))
                angle=np.deg2rad(offset)
                axis=across*sign*np.cos(angle)+toward*np.sin(angle)
                frame=render(q,to_np(n[j]) if normals else vertex_normals(q,f),f,np.zeros(len(f)),
                    B+toward*width*.141,axis,up,width,px)
                cv2.putText(frame,desc[j],(10,21),cv2.FONT_HERSHEY_DUPLEX,.48,(50,206,255),1,cv2.LINE_AA)
                views.append(frame)
            line=np.hstack(views)
            cv2.putText(line,tag,(8,px-10),cv2.FONT_HERSHEY_DUPLEX,.59,(255,236,213),1,cv2.LINE_AA)
            rows[group].append(line)
        del a
        torch.cuda.empty_cache()
    for k,views in rows.items():
        if views:cv2.imwrite(str(W/'review'/f'{who}-{suffix}-{k}.jpg'),np.vstack(views),[cv2.IMWRITE_JPEG_QUALITY,96])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('suffix')
    p.add_argument('tags',nargs='+')
    p.add_argument('--side',default='Left')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--part',default='both')
    p.add_argument('--slugs',nargs='+')
    p.add_argument('--offset',type=float,default=0)
    p.add_argument('--normals',action='store_true')
    args=p.parse_args()
    for who in ([args.who] if args.who else PAIR):
        plates(who,args.tags,side=args.side,part=args.part,suffix=args.suffix,slugs=args.slugs,offset=args.offset,normals=args.normals)

