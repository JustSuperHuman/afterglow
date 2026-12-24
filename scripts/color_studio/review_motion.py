"""Cache the same source motion for every editorial comparison."""
from studio import *
from movement import course
from motion import helper_rotations
from kit import generate,dumbbell
from load_path import space,width
from motion import original
from review_plan import shots
from scipy.ndimage import gaussian_filter1d
import argparse

def cache(who,tag,n,out):
    folder=W/'perform'/out/who
    folder.mkdir(exist_ok=True,parents=True)
    a=Model(who,tag,weld=False)
    generate(who,folder)
    for shot in shots[who]:
        slug=shot.slug
        raw,p,meta=course(a,slug,n)
        # Fix the loaded arm path once and evaluate that common path on all
        # three versions of the rig. Keep the original helper convention.
        raw,p=space(a,slug,raw,p)
        if meta['prop']=='dumbbells':
            for i,gear in enumerate(meta['hardware']):
                dumbbell(folder/f'dumbbell{i}.glb',gear[0][0]*1000,width(a,gear[2][2]-.0275)*1000.)
        joint=shot.side+shot.focus
        k=position(raw,a.jp)
        center=k[:,a.idx[joint]].copy()
        flex=a.analyze(raw,shot.side)['elbow' if shot.focus=='ForeArm' else 'knee']
        amount=step((flex-12)/125.)
        center[:,2]+=shot.forward
        center[:,1]+=shot.up+shot.follow*amount
        if shot.focus=='Leg':
            center[:,2]-=shot.forward*(1.-amount)*.89
        if slug=='press':
            center[:,0]-=.085*amount
        center=gaussian_filter1d(center,n/40,axis=0,mode='nearest')
        camera=np.c_[center[:,0],-center[:,2],center[:,1]]
        if a.profile:
            m=helper_rotations(a,raw,a.profile)
        else:
            m=helper_rotations(a,raw,original)
            for side in SIDES:
                for joint_name,helper in [('ForeArm','Elbow'),('Leg','Knee')]:
                    j=a.idx[side+joint_name];i=a.parents[j]
                    b=a.idx['CC_Base_'+side[0]+'_'+helper+'ShareBone']
                    rot=m[:,i,:3,:3]@rotvec(Rotation.from_matrix(relative(m,j,i)).as_rotvec()*.5)
                    m[:,b,:3,:3]=rot
                    m[:,b,:3,3]=position(m[:,j],a.jp[b])-rot@a.jp[b]
        weights=np.array([a.weights(t)for t in m])
        kit=['dumbbell0','dumbbell1'] if meta['prop'] else []
        np.savez(folder/(slug+'.npz'),mat=m,names=a.joints,w=weights,shapes=a.names,
          camera=camera,gear=p,kit=np.array(kit,dtype='U'),degrees=flex)
        print(who,tag,slug,len(m),round(flex.min()),round(flex.max()),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('label')
    p.add_argument('--frames',type=int,default=96)
    p.add_argument('--who',choices=PAIR)
    args=p.parse_args()
    for who in ([args.who] if args.who else PAIR):
        cache(who,args.tag,args.frames,args.label)
