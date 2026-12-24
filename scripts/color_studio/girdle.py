"""Anatomical travel limits in the mirrored thorax frame.
The pivot on these characters combines clavicular and scapular motion.
Angles are specific to this skeleton and its rest offset.
"""
import numpy as np

def presets(label):
    # Back, forward, down, up, lift-dependent change per boundary, 
    # gradual limit width, maximum incremental clearance yaw/pitch.
    rows={
        'easy':[-47.,22.,-13.,26., 2.,5.,15.,13., 8.,11.,8.],
        'soft':[-39.,18.,-9.,22., -3.,5.,17.,14., 8.,9.,6.],
        'narrow':[-35.,14.,-6.,19., -3.,6.,19.,14., 7.5,8.,5.],
        'aligned':[-33.,18.,-6.,17., -5.,5.,20.,17., 6.,10.,5.],
    }
    return np.deg2rad(rows[label]).tolist()

def frame(x):
    return np.stack([np.arctan2(x[:,2],x[:,0]),
        np.arctan2(x[:,1],np.sqrt(x[:,0]**2+x[:,2]**2))],1)

def limit(x,lo,hi,soft):
    z=np.maximum(x-(hi-soft),0.)
    w=np.maximum((lo+soft)-x,0.)
    return x+soft*(np.tanh(z/soft)-np.tanh(w/soft))-z+w

class Capsule:
    def __init__(self,a,row):
        from shoulder_path import norm,size,shortest,multiply,step
        v=a['A']-a['O']
        self.anchor=v
        self.I=np.broadcast_to(np.eye(3),(len(v),3,3))
        self.length=size(v)
        self.axis=norm(v)
        self.shortest,self.multiply=shortest,multiply
        back,front,low,high,b,f,l,h,soft,yaw,pitch=row
        d=a['D']
        raised=step((d[:,1]+.76)/1.51)
        sweep=step((d[:,2]+.25)/1.1)
        self.lo=np.stack((back+b*raised,low+l*step((d[:,1]+.44)/1.31)),1)
        self.hi=np.stack((front+f*sweep,high+h*raised),1)
        raw=frame(v)
        pad=.033
        self.base=limit(raw,self.lo+pad,self.hi-pad,soft)
        self.lower=np.maximum(self.lo,self.base-[yaw,pitch])
        self.upper=np.minimum(self.hi,self.base+[yaw,pitch])
        self.soft=np.minimum(.046,.46*np.minimum(self.upper-self.base,self.base-self.lower))
        self.start=self.turn(self.base)
        self.start[abs(self.base-raw).max(1)<1.e-10]=np.eye(3)
    def turn(self,angles):
        az,el=angles.T
        c=np.cos(el)
        target=np.column_stack((np.cos(az)*c,np.sin(el),np.sin(az)*c))
        return self.shortest(self.axis,target)
    def solve(self,C):
        angles=frame(self.multiply(C,self.anchor))
        return self.turn(limit(angles,self.lower,self.upper,self.soft))

def clearance(a,params):
    """Clear the front of the ribs before attempting to recover a wrist.
    Five samples along the forearm keep a folded wrist from pulling the
    midpoint through the abdomen. Distances in the local thorax frame, mm.
    """
    from shoulder_path import step
    reach,width,limit,gain,station=params[:5]
    mode=params[5] if len(params)>5 else 0
    E,H,A=a['E'],a['H'],a['A']
    T=.55*E+.45*H
    # Avoid disturbing low hands, reaches behind the body and front raises.
    on=step((T[:,1]+572.)/158.)*step((51.-T[:,1])/137.)
    on*=step((215.-H[:,0])/125.)*step((347.-E[:,0])/117.)
    on*=step((E[:,2]-station+20.)/108.)*step((T[:,2]-station+63.)/103.)
    if mode:
        on=step((T[:,1]+612.)/226.)*step((27.-T[:,1])/171.)
        on*=step((166.-H[:,0])/194.)*step((331.-E[:,0])/182.)
        on*=step((E[:,2]-station+85.)/181.)*step((T[:,2]-station+82.)/152.)
        on*=step((A[:,1]-H[:,1]+8.)/222.)
        if 2<=mode<=3:on*=step((29.-H[:,0])/119.)
        if mode>=4:on*=step((station+318.-H[:,2])/202.)
    q=E[:,None]+(H-E)[:,None]*np.array([0.,.235,.48,.70,.94])[None,:,None]
    x,y,z=q.transpose(2,0,1)
    d=1.-(x/width)**2
    radius=np.sqrt(.5*(d+np.sqrt(d*d+.0016)))
    goal=station+(reach-.060*np.maximum(-y-101.,0.))*radius
    short=np.maximum(goal-z,0.)
    depth=short*short/(short+6.)
    angle=depth/np.maximum(117.,A[:,None,1]-y)
    if mode:
        depth=short*short/(short+14.)
        angle=depth/np.sqrt(77.**2+(A[:,None,1]-y)**2)
        if mode>=3:
            angle*=step((A[:,None,1]-y+18.)/162.)
    u=angle.max(1)
    w=np.exp((15. if mode else 32.)*(angle-u[:,None]))
    travel=(w*angle).sum(1)/w.sum(1)
    return -on*limit*np.tanh(travel*(gain/limit))

def arch(who,label):
    rows={
        'soft':[209.,225.,.71,1.18],
        'deep':[221.,227.,.77,1.28],
        'light':[200.,214.,.65,1.16],
        'sweep':[219.,232.,.81,1.27],
        'calm':[220.,227.,.74,1.23],
        'calmer':[220.,227.,.74,1.23],
        'round':[220.,227.,.74,1.23],
        'restful':[221.,227.,.75,1.24],
    }
    male=who=='mr-color'
    r,w,l,g=rows[label]
    return [r if male else r*.93,w if male else .93*w,l,g,7.33 if male else 56.67]+([dict(calm=1,calmer=2,restful=3,round=4)[label]] if label in ("calm","calmer","restful","round") else [])

def set_profile(a,girdle,settings=None,corridor=None,carry=None):
    if carry:a.profile['Carry']=[carry]
    if corridor:a.profile["Corridor"]=[arch(a.who,corridor)]
    if girdle:a.profile['Girdle']=[presets(girdle)]
    if settings:
        a.profile['ShoulderSettings']=[[*a.profile['ShoulderSettings'][0][:2],*settings]]
    return a.profile
