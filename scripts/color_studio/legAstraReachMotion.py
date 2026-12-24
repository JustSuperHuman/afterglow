"""Cache the moving leg geometry for a trajectory check and the lateral hip cases."""
from legAstraReachMeasure import *


def capture(a,r,side):
    d=np.load(path('Measure',a.who)/f'legAstraReach{side}.npz')
    F=d['F']
    use=(F[:,0]>0.)&(F[:,2]>.015)&(F[:,3]>.07)
    pick=np.unique(np.clip(np.flatnonzero(use)[:,None]+np.arange(-3,4),0,len(F)-1))
    world=[];basis=[];axis=[];joints=[];stance=[]
    for i in range(0,len(pick),360):
        m=r.matrices(pick[i:i+360])
        feet=anchors(a,m,side)
        joints.append(np.stack([feet[k]for k in ['hip','knee','foot','toes']],1))
        axis.append(direction(a,m,side,.38))
        basis.append(feet['basis'])
    point=np.concatenate(joints)
    omega=np.concatenate(axis)
    B=np.concatenate(basis)
    arm=point[:,1:]-point[:,:1]
    first=np.cross(omega[:,None],arm)
    second=np.cross(omega[:,None],first)
    valid=(np.diff(pick,2)==0)&(np.diff(pick)[1:]==1)&np.isin(pick[2:],r.steps,invert=True)
    valid&=np.isin(pick[1:-1],r.steps,invert=True)
    print('kinematics',a.who,side,len(pick),flush=True)
    np.savez_compressed(path('Motion',a.who)/f'legAstraReach{side}.npz',
        rows=pick,valid=valid,P=point[:,1:],Q=first,S=second,B=B)


def study(a,r,side='Right'):
    with np.load(W/'metrics'/f'{a.who}-{SCAN}.npz')as d:
        sel=(d['parts'][d['pair']]==side[0]+'hip').all(1)&(d['span']>135.)
        truth=np.bincount(d['rows'][sel],minlength=len(r.store))
    F=np.load(path('Measure',a.who)/f'legAstraReach{side}.npz')['F']
    airborne=(F[:,0]>.99)&(truth>0)
    ii=np.flatnonzero(airborne)
    print('airborne local hips',a.who,side,'poses',len(ii),'counts',int(truth[ii].sum()),flush=True)
    for rows in np.split(ii,np.where(np.diff(ii)>3)[0]+1):
        if len(rows):print('fold',rows[0],rows[-1],int(truth[rows].sum()),flush=True)
    if a.who!='ms-color'or side!='Right':return
    test=np.r_[29487:29493,29556:29568]
    m,w=motion(a,r,test)
    watch=Contact(a,side,other='fold')
    abdominal=Contact(a,side)
    axis=direction(a,m,side,.38)
    counts=[]
    for phi in [0.,1.,2.,3.,4.,5.,6.,7.,8.,9.,10.]:
        y,u=change(a,m,w,side,axis,np.full(len(test),phi))
        x=watch.eval(y,u)[0][:,0]
        z=abdominal.eval(y,u)[0][:,0]
        if phi==0.:print('baseline mismatch',np.sum(abs(x-truth[test])),flush=True)
        counts.append(x+z)
    for j,p in enumerate(test):
        print('lateral',p,F[p,[1,2,14,15]].round(3),F[p,7].round(1),np.stack(counts)[:,j],flush=True)
    np.savez(path('Motion',a.who)/'legAstraReachFold.npz',rows=test,counts=np.stack(counts))


if __name__=='__main__':
    for who in ('ms-color','mr-color'):
        a=ready(who,SOURCE)
        r=Reader(a,BANK)
        for side in ('Right','Left'):
            capture(a,r,side)
            study(a,r,side)
        del a,r
        gc.collect()
