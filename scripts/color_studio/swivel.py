"""Pose-conditioned knee swivel for mocap. Predict only rotation about
the hip-to-ankle line. This leaves the foot frame and both bone lengths exact.
The same field is evaluated for both sides using reflected hip coordinates.
"""
from stance import *
from studio import step

def features(a,m):
    P=[];basis=m[:,a.idx['Hips'],:3,:3].transpose(0,2,1)
    joints0=[]
    for side in SIDES:
        p,r=joints(a,m,side)
        h,k,f=p
        joints0.append((p,r))
        P.append(np.stack([norm(k-h),norm(f-k),r[0,:,:,2]],1))
    L,R=joints0
    delta=L[0]-R[0]
    h,k,f=delta
    mid=h*.49+k*.51
    shin=k*.65+f*.35
    points=np.stack([mid,k,shin],1)
    # If all stations are far apart, the incoming motion is untouched.
    radii=np.array([271.,279.,263.])
    gate=1.-np.prod(1.-step((radii-size(points))/143.),axis=1)
    values=[]
    for j,mirror in enumerate((1.,-1.)):
        X=np.concatenate([P[j],P[1-j],points*(mirror*.0039)],axis=1)
        X=(X@basis.transpose(0,2,1))*[mirror,1.,1.]
        values.append(X.reshape(len(X),-1))
    return np.stack(values,1),gate,joints0

def angles(raw,gate,net):
    bias=np.asarray(net['offset'])
    src=(raw-bias)
    for k,v in enumerate(net['layers']):
        W=np.asarray(v)
        src=np.tanh(src@W[:,1:].T+W[:,0])
    return src[:,:,0]*gate[:,None]*[1.,-1.]*net['bound']

def rotate(a,src,theta,deltas=None):
    y=src.copy()
    for col,side in enumerate(SIDES):
        idx=np.flatnonzero(abs(theta[:,col])>1.e-7)
        if not len(idx):continue
        i,j,k=[a.idx[side+p]for p in ('UpLeg','Leg','Foot')]
        h=position(src[idx,i],a.jp[i])
        f=position(src[idx,k],a.jp[k])
        R=orient(norm(f-h),theta[idx,col])
        for n in (i,j):
            y[idx,n,:3,:3]=R@src[idx,n,:3,:3]
            y[idx,n,:3,3]=h+multiply(R,src[idx,n,:3,3]-h)
    return y
def swivel(a,src,net):
    x,gate,_=features(a,src)
    return rotate(a,src,angles(x,gate,net))
def read_net(a,folder):
    path=W/'work'/folder/f'{a.who}-swivel.json'
    return json.loads(path.read_text())

