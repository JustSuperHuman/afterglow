"""Track individual foot supports, joint velocities and phase timing on a finished take."""
from studio import *
from setlist import programs
from program import TURN
from scipy.spatial.transform import Rotation
import argparse,torch

def summarize(a,cap):
    ids=np.flatnonzero((a.p[:,1]<.10)&(a.first<a.offsets[4]))
    skin=Skin(a,ids,normals=False,device='cpu')
    groups={}
    for side,sign in zip(SIDES,[1,-1]):
        x,y,z=a.p[ids].T
        mask=sign*x>0
        base=a.head(side+'Foot')[2]
        tip=a.head(side+'ToeBase')[2]
        groups[side+'Heel']=np.flatnonzero(mask&(z<base+.020))
        groups[side+'Ball']=np.flatnonzero(mask&(z>tip-.036)&(z<tip+.025))
        groups[side+'Tip']=np.flatnonzero(mask&(z>=tip+.025))
    report={}
    for slug in [m.slug for m in programs[a.who]]+['switch']:
        c=dict(np.load(W/'perform'/cap/a.who/(slug+'.npz')))
        m=c['mat'];w=c['w']
        q=np.concatenate([to_np(skin.evaluate(m[j:j+18],w[j:j+18],False)[0])*1000. for j in range(0,len(m),18)])
        floor={}
        for key,ix in groups.items():
            points=q[:,ix]
            d=points[:,:,1]
            gap=d.min(1)
            stays=d.max(0)<1.2
            n=d.min(0).argmin()
            slip=np.linalg.norm(np.ptp(points[:,:,::2],axis=0),axis=-1)
            floor[key]=dict(min=float(gap.min()),max=float(gap.max()),maxSlide=float(slip[stays].max()) if stays.any() else None,depthTravel=float(slip[n]),pressure=int(stays.sum()))
        peaks={};jr=position(m,a.jp)
        for key in ('LeftArm','RightHand','Head','Hips','RightLeg','LeftFoot'):
            world=jr[:,a.idx[key]]
            peaks[key]=dict(seam=float(np.linalg.norm(world[0]-world[-1])*1.e3),maxVelocity=float(np.linalg.norm(np.diff(world,axis=0)*30,axis=-1).max()))
        info=report[slug]=dict(floor=floor,motion=peaks)
        print(a.who,slug,[(k,round(v['min'],2),round(v['max'],2),round(v['depthTravel'],2))for k,v in floor.items()],flush=True)
    (W/'metrics'/f'{a.who}-{a.tag}-{cap}-support.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':
    torch.set_num_threads(3)
    for who in PAIR:summarize(Model(who,sys.argv[1]),sys.argv[2])
