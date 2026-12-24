"""Share crossing steps between the pelvis, the free knee pole and foot heading.
No joint scaling or translation of the ankle anchors is permitted.
"""
from swivel import *
from hip_lead import drive
from posture import around
def measure(a,m):
    x,gate,P=features(a,m)
    L,R=P
    B=m[:,a.idx['Hips'],:3,:3]
    h,k,f=L[0]-R[0]
    D=multiply(B.transpose(0,2,1),f)
    ax,ay,az=D.T
    crossing=step((90.-ax)/257.)*step((760.-abs(az))/412.)*step((570.-abs(ay))/275.)
    toes=[position(m[:,a.idx[s+'ToeBase']],a.head(s+'ToeBase'))*1000. for s in SIDES]
    delta=toes[0]-toes[1]
    probes=np.stack([f*.71+delta*.29,delta,1.23*delta-.23*f],1)
    toe=1.-np.prod(1.-step((246.-size(probes))/154.),1)
    g=np.c_[crossing,gate,toe]
    ext=[]
    for j,sgn in enumerate([1.,-1.]):
        u=P[j][1][2,:,:,2]
        v=P[1-j][1][2,:,:,2]
        b=np.stack([u*.62,v*.62,sgn*delta*.0021],1)@B
        ext.append((b*[sgn,1.,1.]).reshape(len(m),-1))
    return np.concatenate([x,np.stack(ext,1)],2),g

def effort(features,gate,net):
    x=features-np.array(net['mean'])
    for layer in net['layers']:
        value=np.array(layer)
        x=np.tanh(x@value[:,1:].T+value[:,0])
    z=x*gate[:,None,:]*np.asarray(net['limit'])*np.array([1.,-1.])[None,:,None]
    if net.get('quiet'):
        u=abs(z)
        z*=step((u-net['quiet']*.25)/(net['quiet']*1.4))
    return np.column_stack((z[:,:,0].mean(1),z[:,:,1],z[:,:,2]))

def yaw(a,m,theta):
    y=m.copy()
    for j,s in enumerate(SIDES):
        rows=np.flatnonzero(abs(theta[:,j])>1.e-7)
        if not len(rows):continue
        R=orient(np.array([0.,1.,0.]),theta[rows,j])
        name=s+'Foot'
        pivot=position(m[rows,a.idx[name]],a.head(name))
        around(m,y,rows,np.array(subtree(a,name)),R,pivot,np.zeros_like(pivot))
    return y
def move(a,m,q):
    z=drive(a,m,twist=q[:,0])
    w=rotate(a,z,q[:,1:3])
    return yaw(a,w,q[:,3:])
def read(a,tag):
    return json.loads((W/'work'/tag/(a.who+'-footing.json')).read_text())
def fit(a,m,tag):
    net=read(a,tag)if isinstance(tag,str)else tag
    return move(a,m,effort(*measure(a,m),net))
