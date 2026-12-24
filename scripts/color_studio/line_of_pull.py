"""Rebuild the load-bearing arm chains around a fixed, cylindrical grip.

The grip is taken from the fitted pose. It can roll on the shaft with the
hand when the wrist changes angle. No finger joint or handle is scaled.
"""
from studio import *
from performance import reach,arc,subtree,rotate_at
from motion import helper_rotations
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from bend_view import ready
import shutil,argparse,torch

def cyclic_filter(values,sigma):
    x=gaussian_filter1d(values[:-1],sigma,axis=0,mode='wrap')
    return np.r_[x,x[:1]]

def rotate(axis,angle):
    return rotvec(axis*angle[:,None])

def mv(q,v):return (q@v[...,None])[...,0]

def signed_arc(a,b,k):
    ua=norm(a-k*(k*a).sum(-1,keepdims=True))
    ub=norm(b-k*(k*b).sum(-1,keepdims=True))
    return np.arctan2((np.cross(ua,ub)*k).sum(-1),(ua*ub).sum(-1))

def segment(a,m,name):
    return position(m[:,a.idx[name]],a.head(name))

def update(a,m,node,rotation,center):
    i=a.idx[node]
    m[:,i,:3,:3]=rotation@m[:,i,:3,:3]
    m[:,i,:3,3]=center-m[:,i,:3,:3]@a.head(node)

def chain(A,B,C,dest,pole=None,eps=1.e-6):
    one=np.linalg.norm(A-B,axis=1)
    two=np.linalg.norm(C-B,axis=1)
    sep=dest-A
    length=np.linalg.norm(sep,axis=1)
    L=np.minimum(one+two-eps,length)
    x=(one*one-two*two+L*L)/(2.*L)
    forward=norm(sep)
    pole=B-A if pole is None else pole
    lateral=norm(pole-forward*(pole*forward).sum(-1,keepdims=True))
    mid=A+x[:,None]*forward+np.sqrt(np.maximum(0.,one*one-x*x))[:,None]*lateral
    return mid,A+L[:,None]*forward

def attach(a,m,s,A,B,C,E,D,R):
    update(a,m,s+'Arm',arc(norm(B-A),norm(E-A)),A)
    update(a,m,s+'ForeArm',arc(norm(C-B),norm(D-E)),E)
    # Every phalanx and hand helper follows one rigid rotation.
    ix=subtree(a,s+'Hand')
    rotate_at(m,ix,R,C)
    m[:,:,:3,3][:,ix]+=(D-C)[:,None]

def hand_axis(a,m,s):
    return m[:,a.idx[s+'Hand'],:3,:3]@a.axis(s+'ForeArm',s+'Hand')

def row(a,m,gain,gear,lead):
    k=gear[:,0,:3,1]
    base=gear[:,0,:3,3].copy()
    load=np.sin(np.linspace(0.,np.pi,len(m)))**2
    delta=load[:,None]*np.array([0.,-.018,lead])
    gear[:,0,:3,3]+=delta
    for i,s in enumerate(SIDES):
        sign=1.-2.*i
        A,B,C=[segment(a,m,s+b) for b in ('Arm','ForeArm','Hand')]
        d=hand_axis(a,m,s)
        # The solver iterates because moving the wrist rotates the forearm,
        # which in turn changes the desired wrist direction.
        alpha=np.zeros(len(m))
        pole=B-A
        for j in range(10):
            R=rotate(k,alpha)
            goal=base+delta+mv(R,C-base)
            U,D=chain(A,B,C,goal,pole)
            want=signed_arc(d,norm(D-U),k)
            alpha=.35*alpha+.65*np.clip(want*gain,-.95,.95)
            alpha=cyclic_filter(alpha,max(.75,len(m)/84))
        R=rotate(k,alpha)
        goal=base+delta+mv(R,C-base)
        E,D=chain(A,B,C,goal,pole)
        attach(a,m,s,A,B,C,E,D,R)
        print('row',s,'hand travel degrees',np.degrees([alpha.min(),alpha.max()]).round(1),
              'miss mm',round(1000*np.linalg.norm(D-goal,axis=1).max(),3),flush=True)

def relocate(a,m,amount):
    # Move the hips and torso with the feet planted in world space.
    m[:,:,:3,3]+=amount[:,None]
    for s in SIDES:
        miss=reach(a,m,s,-amount,arm=False)
        print('root move',s,'foot error mm',round(1000*np.linalg.norm(miss,axis=1).max(),4),flush=True)

def deadlift(a,m,gain,gear,lead,fixed=None):
    k=gear[:,0,:3,1]
    base=gear[:,0,:3,3].copy()
    course=np.sin(np.linspace(0.,np.pi,len(m)))**2
    new=base.copy()
    new[:,2]+=course*lead
    arms=[]
    delta=np.zeros_like(base)
    shoulders=.5*(segment(a,m,'LeftArm')+segment(a,m,'RightArm'))
    delta[:,0]=(.92*(base[:,0]-shoulders[:,0]))
    for i,s in enumerate(SIDES):
        A,B,C=[segment(a,m,s+b) for b in ('Arm','ForeArm','Hand')]
        d=hand_axis(a,m,s)
        l1=np.linalg.norm(B-A,axis=1);l2=np.linalg.norm(C-B,axis=1)
        rest=6.7 if i==0 else 7.7
        length=np.sqrt(l1*l1+l2*l2+2*l1*l2*np.cos(np.deg2rad(rest)))
        alpha=np.zeros(len(m))
        for j in range(11):
            R=rotate(k,alpha)
            off=mv(R,(C if fixed is None else fixed[i])-base)
            v=new+off-(A+delta)
            v[:,1]=-np.sqrt(np.maximum(.001,length*length-v[:,0]**2-v[:,2]**2))
            y=A[:,1]+v[:,1]-off[:,1]
            alpha=.19*alpha+.81*signed_arc(d,norm(v),k)*gain
            alpha=cyclic_filter(np.clip(alpha,-.75,.75),max(.8,len(m)/88))
        arms.append((R,y,off,C))
    # One level bar. Let a small rise of the clavicles accommodate the
    # remaining asymmetry at the shoulders instead of buckling an elbow.
    mean=.5*(arms[0][1]+arms[1][1])
    floor=.5*(base[0,1]+base[-1,1])
    lift=np.maximum(0.,floor-mean)
    pad=max(lift[0],lift[-1])+.0001
    lift0=pad*(1.-course)**4
    delta[:,1]=np.maximum(lift0,lift)
    new[:,1]=mean+delta[:,1]
    # Exact end contact. Ease away from the known grounded first frame.
    gap=(new[0,1]-floor)*(1-np.linspace(0.,1,len(m)))+(new[-1,1]-floor)*np.linspace(0.,1,len(m))
    new[:,1]=np.maximum(floor,new[:,1]-gap*(1.-course)**5)
    relocate(a,m,delta)
    gear[:,0,:3,3]=new
    for i,s in enumerate(SIDES):
        sign=1.-2.*i
        R,y,offset,_=arms[i]
        clav=s+'Shoulder'
        root=segment(a,m,clav)
        target=new+offset
        I,J,K=[segment(a,m,s+b) for b in ('Arm','ForeArm','Hand')]
        actual=np.linalg.norm(target-I,axis=1)
        want=np.linalg.norm(np.c_[target[:,0]-I[:,0],y+delta[:,1]+offset[:,1]-I[:,1],target[:,2]-I[:,2]],axis=1)
        # Solve the arm origin on its actual clavicle sphere.
        center=norm(target-root)
        radius=np.linalg.norm(I-root,axis=1)
        length=np.linalg.norm(target-root,axis=1)
        x=(length**2+radius**2-want**2)/np.maximum(2.*length,.001)
        radial=I-root
        pole=norm(radial-center*(center*radial).sum(-1,keepdims=True))
        wish=root+x[:,None]*center+np.sqrt(np.maximum(0,radius**2-x*x))[:,None]*pole
        rotate_at(m,subtree(a,clav),arc(norm(I-root),norm(wish-root)),root)
        A,B,C=[segment(a,m,s+b) for b in ('Arm','ForeArm','Hand')]
        guide=np.broadcast_to([sign*.64,0.,-.82],A.shape)
        E,D=chain(A,B,C,target,guide)
        # Chain motion above included a clavicle turn. Cancel it in the grip.
        attach(a,m,s,A,B,C,E,D,R@arc(norm(wish-root),norm(I-root)))
        print('deadlift',s,'clavicle change mm',np.percentile(np.linalg.norm(I-A,axis=1)*1000,[0,50,100]).round(2),
              'hand error mm',round(1000*np.linalg.norm(D-target,axis=1).max(),4),flush=True)

def rebuild(a,data,slug,opt):
    m=data['mat'].copy();gear=data['gear'].copy()
    if slug=='row':row(a,m,opt.row,gear,opt.lead)
    if slug=='deadlift':deadlift(a,m,opt.deadlift,gear,opt.depth)
    profile={key:value for key,value in a.profile.items() if key!='Thumb'}
    data['mat']=helper_rotations(a,m,profile)
    data['gear']=gear
    data['w']=np.array([a.weights(t)for t in data['mat']])
    for s in SIDES:
        info=a.analyze(data['mat'],s)
        print(a.who,slug,s,*[key+'='+' '.join(str(float(v)) for v in np.percentile(info[key],[0,50,100]).round(1))
             for key in ['elbow','hand-swing','hand-twist']],flush=True)
    return data

def run(opt):
    for who in ([opt.who]if opt.who else PAIR):
        a=ready(who,opt.tag)
        src=W/'perform'/opt.base/who
        dst=W/'perform'/opt.output/who
        dst.mkdir(exist_ok=True,parents=True)
        assert src.resolve()!=dst.resolve()
        for file in src.iterdir():
            name=file.stem
            if name in opt.slugs and file.suffix=='.npz':
                data=rebuild(a,dict(np.load(file)),name,opt)
                np.savez(dst/file.name,**data)
            elif file.suffix in ('.npz','.glb'):shutil.copyfile(file,dst/file.name)
        del a
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tag')
    parser.add_argument('output')
    parser.add_argument('--who',choices=PAIR)
    parser.add_argument('--slugs',nargs='+',default=['row','deadlift'])
    parser.add_argument('--base',default='show120')
    parser.add_argument('--row',type=float,default=.91)
    parser.add_argument('--deadlift',type=float,default=.92)
    parser.add_argument('--lead',type=float,default=.012)
    parser.add_argument('--depth',type=float,default=-.023)
    run(parser.parse_args())
