"""One motion and camera path per exercise, shared across before/after and solo films."""
from reps import *
import argparse
from scipy.spatial.transform import RotationSpline
from scipy.ndimage import gaussian_filter1d

SETS={
    'bends':[
        ('curl','Hammer curl',-41,-24,6,'upper'),
        ('press','Dumbbell press',22,5,2,'press'),
        ('wide','Wide curl',50,68,7,'arm'),
        ('lunge','Split squat',-71,-48,5,'legs'),
        ('squat','Front squat',43,24,6,'full'),
        ('squat','Knee tracking',91,70,5,'knee'),
    ],
    'upper':[
        ('curl','Hammer curl',-34,-11,7,'upper'),('raise','Lateral raise',-5,18,5,'raise'),
        ('arnold','Arnold press',48,22,2,'press'),('row','Bent-over row',-70,-46,7,'row'),
        ('press','Overhead press',22,-7,1,'press')],
    'lower':[
        ('squat','Front squat',42,16,6,'full'),('lunge','Split squat',-42,-70,4,'full'),
        ('deadlift','Deadlift',72,39,4,'full'),('twist','Squat rotation',-11,15,6,'full')]
}

def resample(m,f):
    if m.shape[1]==0:return m[f.astype('i')].copy()
    shape=m.shape
    y=np.empty((len(f),*shape[1:]))
    vec=Rotation.from_matrix(m[:,:,:3,:3].reshape(-1,3,3)).as_quat().reshape(len(m),-1,4)
    sign=np.cumprod(np.where((vec[1:]*vec[:-1]).sum(2,keepdims=True)<0,-1.,1.),axis=0)
    vec[1:]*=sign
    u=CubicSpline(np.arange(len(m)),vec)(f)
    y[:,:,:3,:3]=Rotation.from_quat(u.reshape(-1,4)).as_matrix().reshape(len(f),-1,3,3)
    y[:,:,:3,3]=CubicSpline(np.arange(len(m)),m[:,:,:3,3])(f)
    y[:,:,3,:]=[0,0,0,1]
    return y

def course(a,slug,count):
    x,prop,meta=sample(a,slug)
    f=np.linspace(0,len(x)-1,count)
    m=resample(x,f)
    gear=resample(prop,f)
    k=position(m,a.jp)
    i=a.idx
    axis=k[:,i['LeftArm']]-k[:,i['RightArm']]
    angle=np.median(np.arctan2(-axis[:,2],axis[:,0]))
    base=(k[0,i['LeftFoot']]+k[0,i['RightFoot']])*.5
    base[1]=0
    y=np.eye(4)
    y[:3,:3]=orient(np.array([0.,1.,0]),-angle)
    y[:3,3]=-y[:3,:3]@base
    m=y@m
    kit=np.zeros((count,2,4,4))
    kit[:,:gear.shape[1]]=y@gear
    return m,kit,meta

def timeline(a,program,frames):
    sets=SETS[program]
    movies=[]
    headers=[]
    for j,(slug,title,az,az2,elev,kind) in enumerate(sets):
        count=frames
        m,p,meta=course(a,slug,count)
        k=position(m,a.jp)
        i=a.idx
        u=np.linspace(0,1,count)
        u=.7*u+.3*step(u)
        view=(1-u)*az+u*az2
        center=np.zeros((count,3))
        female=a.who=='ms-color'
        if kind=='upper':
            center[:]=[0.,1.289 if female else 1.279,.065]
            span=1.30
        elif kind=='press':
            center[:]=[0,1.625 if female else 1.662,.10]
            span=1.43
        elif kind=='arm':
            center[:]=[.151,1.281 if female else 1.271,.114]
            span=1.367
        elif kind=='full':
            center[:]=[0,.925 if female else .910,.078]
            span=2.17
        elif kind=='row':
            center[:]=[0,1.012,.12]
            span=1.83
        elif kind=='raise':
            center[:]=[0,1.125,.06]
            span=2.31
        elif kind=='knee':
            center=(k[:,i['LeftUpLeg']]+k[:,i['LeftLeg']])/2
            center[:,1]-=.056
            center=gaussian_filter1d(center,count/27,axis=0)
            span=.892
        elif kind=='legs':
            center[:]=[0,.876,.058]
            span=2.046
        else:raise ValueError(kind)
        equip=0 if not meta['prop'] else 1 if meta['prop']=='dumbbells' else {'row':2,'deadlift':3,'overhead':4}[slug]
        track=np.column_stack([center,(1.018-.036*u)*span,np.radians(view),np.full(count,np.radians(elev)),np.full(count,equip)])
        headers.append(dict(slug=slug,title=title,kind=kind,start=sum(len(row[0])for row in movies),frames=count))
        movies.append((m,p,track))
    return headers,*map(np.concatenate,zip(*movies))

def export(who,base,tag,output,program,frames,size):
    folder=W/'movement'/output/program/who
    folder.mkdir(exist_ok=True,parents=True)
    a=Model(who,'baseline',weld=False)
    chapters,M,P,C=timeline(a,program,frames)
    keys=[v['start']+round(t*(v['frames']-1)) for v in chapters for t in (0,.25,.51,.77,.97)]
    (folder/'keys.txt').write_text('\n'.join(map(str,keys)))
    (folder/'size.txt').write_text(str(size))
    (folder/'plan.json').write_text(json.dumps(dict(who=who,base=base,tag=tag,frames=len(C),size=size,chapters=chapters),indent=2))
    # The earlier and revised models are evaluated independently, starting at identical
    # finger, hand, arm, leg, head and torso control matrices on every frame.
    for version in [base,tag]:
        out=folder/(version+'.bin')
        if version=='skip':continue
        actor=a if version=='baseline' else Model(who,version,weld=False)
        assert actor.joints==a.joints and np.allclose(actor.jp,a.jp,atol=.00001)
        m=helper_rotations(actor,M,actor.profile) if actor.profile else M.copy()
        weights=np.stack([actor.weights(x)for x in m])
        np.column_stack([C,m.transpose(0,1,3,2).reshape(len(C),-1),weights,P.transpose(0,1,3,2).reshape(len(C),-1)]).astype('<f4').tofile(out)
        print('exported',version,out,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('who')
    parser.add_argument('base')
    parser.add_argument('tag')
    parser.add_argument('output')
    parser.add_argument('program',choices=SETS,default='bends',nargs='?')
    parser.add_argument('--frames',type=int,default=108)
    parser.add_argument('--size',type=int,default=1280)
    args=parser.parse_args()
    if args.who=='pair':
        for who in PAIR:
            args.who=who;export(**vars(args))
    else:export(**vars(args))
