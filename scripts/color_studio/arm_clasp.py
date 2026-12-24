"""Use both entire hands to select a coherent direction through a clasp.
A pile of independent normals on interleaved fingertips cannot tell which
side should pass over the other. The clock is a regularizer during fitting.
Runtime uses only the current posture.
"""
from arm_envelope import *
from bend_view import ready
import math

def close(a,bank,threshold):
    ids=[a.idx[s+'Hand']for s in SIDES]
    ix=(16*np.array(ids)[:,None]+np.arange(16)).ravel()
    m=bank.store[:,ix].astype(float).reshape(-1,len(ids),4,4).transpose(0,1,3,2)
    p=1000.*position(m,a.jp[ids])
    c=p+m[:,:,:3,0]*np.array([81.,-81.])[None,:,None]
    return np.flatnonzero(np.linalg.norm(c[:,0]-c[:,1],axis=-1)<threshold)

def spiral(n):
    j=np.arange(n)
    y=2.*(j+.5)/n-1.
    f=j*(np.pi*(3.-np.sqrt(5.)))
    r=np.sqrt(np.maximum(0.,1.-y*y))
    return np.stack([r*np.cos(f),y,r*np.sin(f)],1).astype('f')

def directions(metrics,axes,w):
    # Pull apart in the direction that least moves the original pose.
    # Avoid alternating directions through neighbouring poses of one hold.
    proj=np.maximum(metrics+6.,0.)
    cost=proj**2+metrics*.06
    samples=np.maximum(proj,1.9)
    dot=(axes@axes.T).clip(-1,1)
    counts=len(cost);idx=np.arange(len(axes))
    settle=cost[0]
    chosen=[]
    for i in range(1,counts):
        delta=(samples[i-1][:,None]-samples[i][None])**2+2.*(1.-dot)*samples[i-1][:,None]*samples[i][None]
        new=settle[:,None]+w*delta
        back=new.argmin(0)
        settle=cost[i]+new[back,idx]
        chosen.append(back)
    i=settle.argmin()
    keys=[i]
    for h in reversed(chosen):
        i=h[i];keys.append(i)
    return np.array(keys[::-1])

def line(axes,surf,A,B):
    ax=axes.T
    a=surf[A]@ax;b=surf[B]@ax
    return b.max(0)-a.min(0)
def palm_frames(a,bank,o):
    steps=bank.adjacent()
    rows=close(a,bank,o.range)
    if o.focus:
        rows=rows[np.min(abs(rows[:,None]-np.array(o.focus)[None]),axis=1)<=o.window]
    mask=sources(a)
    sides=[]
    for s in (9,8):
        selected=np.flatnonzero(mask==s)
        keep=scatter(1000.*a.p[selected],o.grid)
        sides.append(selected[keep])
    ids=np.concatenate(sides)
    A=slice(0,len(sides[0]));B=slice(len(sides[0]),len(ids))
    loads=node_weights(a,ids)
    skin=Skin(a,ids,normals=False)
    axes=spiral(o.samples)
    print('approaches',a.who,len(rows),[len(p)for p in sides],flush=True)
    tic=time.monotonic()
    table=np.zeros((len(rows),len(axes)),np.float32)
    positions=np.empty((len(rows),len(ids),3),np.float32)
    poses=np.empty((len(rows),3,3));hips=np.empty((len(rows),3))
    for k in range(0,len(rows),48):
        z=slice(k,k+48);s=rows[z];m=bank.matrices(s)
        w=complete_weights(a,m,bank.coefs(s),bank.spec['shapes'])
        q=to_np(skin.evaluate(m,w,False)[0])*1000.
        j=a.idx['Spine2']
        R=m[:,j,:3,:3]
        c=position(m[:,j],a.jp[j])*1000.
        positions[z]=((q-c[:,None])@R)
        poses[z]=R;hips[z]=c
        for i in range(k,min(len(rows),k+48)):table[i]=line(axes,positions[i],A,B)
        if k%768==0:print(k,round(time.monotonic()-tic,2),flush=True)
    use=np.flatnonzero(table.min(1)>-o.margin)
    print('approaches eligible',len(use),'peak mm',np.round(np.percentile(table.min(1),[50,95,99,100]),1),flush=True)
    pick=np.full(len(rows),-1,int)
    for group in np.split(use,np.flatnonzero(steps[rows[use[1:]]]!=rows[use[:-1]])+1):
        if len(group):pick[group]=directions(table[group],axes,o.smooth)
    result=[]
    for i in use:
        row=rows[i]
        first=axes[pick[i]].astype(float)
        axis=first
        centers=positions[i]
        for r in (.136,.057,.019,.008):
            p=unitv(np.cross(axis,np.eye(3)[abs(axis).argmin()]))
            v=np.cross(axis,p)
            t=np.arange(12)*np.pi/6.
            tangent=np.cos(t)[:,None]*p+np.sin(t)[:,None]*v
            trial=unitv(np.vstack([axis,axis+tangent*r]))
            gap=line(trial,centers,A,B)
            value=gap+(1.-trial@first)*51.
            axis=trial[value.argmin()]
        scores=centers@axis
        small=scores[A].min()
        large=scores[B].max()
        depth=large-small
        # The support average supplies a stable lever arm for flat palms.
        def support(pts,dist,ld):
            alpha=np.exp(-dist/1.19);alpha/=alpha.sum()
            h=poses[i]@(alpha@pts)+hips[i]
            return h,np.einsum('n,nij->ij',alpha,ld)
        P,r=support(centers[A],scores[A]-small,loads[A])
        Q,l=support(centers[B],large-scores[B],loads[B])
        wt=o.strength*min(1.,max(.08,(depth+o.margin)/o.margin))
        if o.focus and row in o.focus:
            print('chosen',row,'initial/reviewed',round(float(table[i].min()),2),round(depth,2),'axis',axis.round(2),flush=True)
        result.append([row,9,8,P,Q,poses[i]@axis,depth,wt,[r,l]])
    return [np.array(group)for group in zip(*result)]

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest')
    p.add_argument('--who',choices=PAIR,nargs='+',default=PAIR)
    p.add_argument('--source',default='march128')
    p.add_argument('--bank',default='set128')
    p.add_argument('--field',default='soft108')
    p.add_argument('--tag')
    p.add_argument('--focus',type=int,nargs='+')
    for key,value in dict(range=252.,window=15,grid=4.65,samples=218,smooth=2.85,margin=16.,strength=1.04).items():
        p.add_argument('--'+key,type=type(value),default=value)
    o=p.parse_args()
    torch.set_num_threads(2)
    for who in o.who:
        with threadpool_limits(limits=1,user_api='blas'):
            build(ready(who,o.tag or ('sleeveM103' if who==PAIR[0]else 'sleeveF104')),o,palm_frames)

