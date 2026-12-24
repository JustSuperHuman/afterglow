"""Look at a selected set of true motion-library frames from a joint-local camera."""
from studio import *
from cycle_eval import Reader
from bend_view import ready
from batched_response import coefficients
from attachments import head
from clay import render,vertex_normals
from arm_field import contact,read
from numba import set_num_threads
import argparse,cv2,torch,gc

def run(o):
    output=[]
    for tag in o.tags:
        a=ready(o.who,tag)
        data=Reader(a,'dense0' if o.girdle else o.bank)
        if o.girdle:
            from girdle import set_profile
            from dense_prepare import forward
            b=Model(o.who,'trial52',weld=False)
            set_profile(b,o.girdle,o.settings,o.corridor,o.carry)
            assert b.joints==a.joints
        # Include nail and collar primitives, especially Ms Color's separate neck bridge.
        ids=np.arange(len(a.first))
        remap=np.full(len(a.p),-1)
        remap[ids]=np.arange(len(ids))
        k=head(a)
        body=remap[a.f]
        f=np.concatenate((body[(body>=0).all(1)],k.f+len(ids))).astype(np.int32)
        skin=Skin(a,ids,normals=False)
        for variant in o.fields:
            rows=np.array(o.rows)
            if o.sparse:
                from pose_bank import bank
                m=bank(a,o.sparse)[0][rows].astype(float)
            else:m=data.matrices(rows)
            if o.girdle:
                o.arms=variant if variant!='input'else None
                m=forward(b,m,o)
                from sleeve import frames
                ctrl=frames(a,o.focus[0].replace('Arm','') if o.focus[0].endswith('Arm') else 'Right',m)
                for r,row in enumerate(rows):
                    print(row,'A',np.round(ctrl['A'][r],1),'D',np.round(ctrl['D'][r],3),'H',np.round(ctrl['H'][r],1),flush=True)
            elif variant=='aligned':
                from forearm_alignment import apply
                from arm_assess import restore
                m=restore(a,m,apply(a,m,o.alignment),False)
            elif variant.startswith('line'):
                from step_arc import cross
                from arm_assess import restore
                m=restore(a,m,cross(a,m,variant),False)
            elif variant!='input':
                from arm_assess import restore
                m=restore(a,m,contact(a,m,read(a,variant)),False)
            if o.fingers:
                from app_profile import configure_grip
                from finger_settle import move
                configure_grip(a,o.fingers)
                m=move(a,m,a.profile['GripTravel'][0])
            X=coefficients(a,m,2)
            v=to_np(skin.evaluate(m,X,False)[0])
            v=np.concatenate([v,k.evaluate(m)],1)
            for r,q in enumerate(v):
                R=m[r,a.idx[o.frame],:3,:3]
                P=position(m[r],a.jp)
                center=np.mean(P[[a.idx[x]for x in o.focus]],0)+R@np.array(o.offset)
                up=R[:,1]
                vectors=[]
                n=vertex_normals(q,f)
                for yaw in o.yaw:
                    angle=np.radians(yaw)
                    axis=R@np.array([np.sin(angle),o.tilt,np.cos(angle)])
                    frame=render(q,n,f,np.zeros(len(f)),center,axis,up,o.width,o.px,1)
                    label=f'{tag} {variant} {rows[r]}'
                    cv2.putText(frame,label,(9,21),cv2.FONT_HERSHEY_DUPLEX,.44,(90,199,255),1,cv2.LINE_AA)
                    vectors.append(frame)
                output.append(np.hstack(vectors))
        del skin,a,data
        gc.collect()
    where=W/'review'/(o.label+'.jpg')
    assert cv2.imwrite(str(where),np.vstack(output),[cv2.IMWRITE_JPEG_QUALITY,96])
    print(where,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('label');p.add_argument('who',choices=PAIR)
    p.add_argument('rows',type=int,nargs='+')
    p.add_argument('--tags',nargs='+',default=['trial52']);p.add_argument('--fields',nargs='+',default=['input'])
    p.add_argument('--focus',nargs='+',default=['RightArm'])
    p.add_argument('--frame',default='Spine2');p.add_argument('--fingers')
    p.add_argument('--yaw',type=float,nargs='+',default=[0.,-85.,135.])
    p.add_argument('--width',type=float,default=.47)
    p.add_argument('--tilt',type=float,default=0.)
    p.add_argument('--offset',type=float,nargs=3,default=[0.,-.062,0.])
    p.add_argument('--bank',default='set100')
    p.add_argument('--carry',nargs=5,type=float);p.add_argument('--corridor');p.add_argument('--girdle');p.add_argument('--settings',nargs=8,type=float)
    p.add_argument('--trunk',default='field57');p.add_argument('--swivel',default='swivel50')
    p.add_argument('--footing',default='footing66');p.add_argument('--resettle',action='store_true')
    p.add_argument('--sparse')
    p.add_argument('--nape',action='store_true')
    p.add_argument('--alignment',type=float,nargs=2,default=[32.,5.])
    p.add_argument('--px',type=int,default=343)
    torch.set_num_threads(2);set_num_threads(2)
    run(p.parse_args())
