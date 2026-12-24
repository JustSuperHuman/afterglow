"""Interpolate captured local rotations on the short arc and measure the path.
The interpolation is a continuity stress test, not reconstructed source footage.
"""
from shoulder_path import *

def variations(a,m,side,steps):
    C,A,E,H=[a.idx[side+t] for t in ('Shoulder','Arm','ForeArm','Hand')]
    B=a.idx['Spine2']
    # Only adjacent samples of the same non-looping motion.
    first=np.arange(len(m)-1)
    first=first[first%24!=23]
    t=np.linspace(0,1,steps+1)
    def sample(i,j):
        R=relative(m,i,j).astype(float)
        prev=R[first];after=R[first+1]
        axis=Rotation.from_matrix(np.swapaxes(prev,-1,-2)@after).as_rotvec()
        return (prev[:,None]@rotvec(axis[:,None]*t[None,:,None])).reshape(-1,3,3)
    X=sample(C,B);Y=X@sample(A,C);Z=Y@sample(E,A)
    sigma=np.array([1. if side=='Left'else -1.,1.,1.])
    origin=(a.jp[C]-np.array([0.,a.hh,0.]))*sigma*1000.
    p=origin+X@(a.jp[A]-a.jp[C])*sigma*1000.
    q=p+Y@(a.jp[E]-a.jp[A])*sigma*1000.
    r=q+Z@(a.jp[H]-a.jp[E])*sigma*1000.
    data=dict(O=np.broadcast_to(origin,p.shape).copy(),A=p,E=q,H=r,D=norm(q-p),Y=Y[:,:,1]*sigma,Z=Y[:,:,2]*sigma)
    return data,first

def study(opt):
    for who in PAIR:
        a=Model(who,'exhibit',weld=False)
        m,_=a.load_capture(True)
        params=json.loads((W/'work'/opt.profile/f'{who}-envelope.json').read_text())
        report={}
        for side in SIDES:
            d,idx=variations(a,m,side,opt.steps)
            raw=np.full((len(idx),opt.steps),.00001)
            def diff(q):
                return np.diff(q.reshape(-1,opt.steps+1,3),axis=1)
            for label in ['E','H','A']:
                raw=np.maximum(raw,size(diff(d[label])))
            u,r,b,projected,g=transfer(d,params,goal=opt.goal,clavicle=opt.clavicle,cost=opt.cost,
              passes=opt.passes,reach=opt.reach,lock=opt.lock,sign=1. if side=='Left'else -1.,gradient=opt.gradient,project=opt.project,soft=opt.soft,damping=opt.damping,fade=opt.fade)
            plus=diff(projected['E'])-diff(d['E'])
            delta=size(plus)
            # Evaluate the response per unit input including changes in roll.
            velocity=np.maximum(raw,85.*size(diff(d['Y'])))
            influence=delta/velocity.clip(.22)
            ratio=size(diff(projected['E']))/velocity.clip(.22)
            K=delta.max(1)>.10
            turn=size(np.diff(plus,axis=1))/(.1+.5*(velocity[:,:-1]+velocity[:,1:]))
            peak=int(np.argmax(delta.max(1)))
            triple=lambda x:np.round(np.percentile(x,[50,95,100]),3).tolist()
            report[side]=dict(affected=int(K.sum()),handError=triple(g['hand']),
                elbowDelta=triple(g['elbow']),relativeSpeed=triple(ratio[K]),
                maxSensitivity=triple(influence[K]),acceleration=triple(turn[K]),
                peakStep=triple(delta[K]),worstVelocitySample=int(idx[peak]),
                worstAccelSample=int(idx[np.argmax(turn.max(1))]))
            print(who,side,len(d['A']),report[side],flush=True)
        (W/'metrics'/f'{who}-{opt.label}-smooth.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('profile');p.add_argument('label')
    p.add_argument('--steps',type=int,default=24)
    p.add_argument('--goal',type=float,default=4.8)
    p.add_argument('--clavicle',type=float,default=1.35)
    p.add_argument('--cost',type=float,default=30.)
    p.add_argument('--reach',type=float,default=1.)
    p.add_argument('--passes',type=int,default=7)
    p.add_argument('--lock',type=float,default=.99)
    p.add_argument('--gradient',type=float,default=.52)
    p.add_argument('--save',action='store_true')
    p.add_argument('--damping',type=float,default=1.8)
    p.add_argument('--fade',type=float,default=0.)
    p.add_argument('--soft',type=float,default=21.)
    p.add_argument('--project',type=float,default=0.)
    study(p.parse_args())
