"""Toe boxes for imported steps. Keep the ankle fixed. At floor contact the
only free rotation is yaw, so the sole and the toes keep their exact height.
"""
from stance_guard import *

def guides_foot(who):
    if who=='mr-color':
        return [
            [0, -6,-59,9,36],[0,-5,-16,4,33],
            [1,-8,-11,-20,34],[1,-10,-18,22,40],[1,-11,-18,65,40],[1,-11,-26,111,43],
            [2,-14,12,-4,47],[2,-18,10,20,45],[2,-34,4,45,33],[2,-48,1,61,18],[2,4,5,32,20]]
    return [
        [0, 0,-55,0,32],[0,0,-21,0,31],
        [1,0,-12,-17,31],[1,0,-13,29,41],[1,-4,-15,68,39],[1,-6,-20,116,44],
        [2,-9,13,-8,48],[2,-12,9,17,47],[2,-23,5,40,40],[2,-41,3,64,23],[2,6,3,40,24]]
def points(a,m,s,G,sign):
    ix=[a.idx[s+n]for n in ('Leg','Foot','ToeBase')]
    b=position(m[:,ix],a.jp[ix])*1000.
    center=b[:,1]
    R=m[:,ix,:3,:3]
    j=G[:,0].astype(int)
    # The lower shin is expressed relative to the ankle pivot.
    off=G[:,1:4]*[sign,-1.,1.]
    off[:,1]=np.where(j==2,G[:,2],np.where(j==1,G[:,2],off[:,1]))
    v=(R[:,j]@off[...,None])[...,0]
    v[:,j==2]+=b[:,2,None]-center[:,None]
    return center,v
def shoe_field(U,V,r,smooth=1.38):
    diff=U[:,:,None]-V[:,None]
    dist=size(diff).clip(1.e-7)
    h=dist-r[:,None]-r[None,:]
    h[:,:2,:2]+=900.
    low=h.min((1,2))
    w=np.exp((low[:,None,None]-h)/smooth)
    total=w.sum((1,2))
    n=diff*(w/dist/total[:,None,None])[...,None]
    return low-smooth*np.log(total),n.sum(2),-n.sum(1)
def shoes(a,m,goal=2.5,limit=.199,loops=7,trace=False):
    G=np.array(guides_foot(a.who))
    r=G[:,4]
    p=[points(a,m,s,G,sgn)for s,sgn in zip(SIDES,[1,-1])]
    prev=shoe_field(*[f[:,None]+v for f,v in p],r)[0]
    rows=np.flatnonzero(prev<goal)
    if len(rows)==0:return m
    d=[]
    for i,(f,v) in enumerate(p):
        center,other=f[rows],p[1-i][0][rows]
        lift=smoothstep((center[:,1]-other[:,1]-29.)/101.)
        d.append(dict(v=v[rows],f=center,w=np.column_stack((.63*lift,1.+.43*lift,.63*lift)),change=np.zeros_like(center),u=v[rows].copy()))
    for j in range(loops):
        g,*gradient=shoe_field(*[s['f'][:,None]+s['u']for s in d],r)
        deficit=np.maximum(goal-g,0.)
        den=np.full(len(rows),13.**2)
        for s,h in zip(d,gradient):
            tor=np.cross(s['u'][:,2:],h[:,2:]).sum(1)
            adj=tor*s['w']
            den+=dot(adj,tor)
            s['torque']=adj
        amt=deficit**2/(deficit+1.8)/den
        for s in d:
            s['change']+=cap(amt[:,None]*s['torque'],.057)
            s['rot']=rotvec(cap(s['change'],limit))
            s['u'][:,2:]=s['v'][:,2:]@s['rot'].transpose(0,2,1)
    if trace:print('shoes',len(rows),'minimum',prev.min(),'final',np.percentile(g,[0,10,50,100]),flush=True)
    out=m.copy()
    for side,s in zip(SIDES,d):
        ix=np.array(subtree(a,side+'Foot'))
        z=out[rows[:,None],ix]
        pivot=s['f'][:,None]*.001
        z[:,:,:3,:3]=s['rot'][:,None]@z[:,:,:3,:3]
        z[:,:,:3,3]=pivot+(z[:,:,:3,3]-pivot)@s['rot'].transpose(0,2,1)
        out[rows[:,None],ix]=z
    return out

