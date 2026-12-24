"""Author the new controllers, preserve the neutral pose, and serialize fitted sparse targets."""
import json
from pathlib import Path
import numpy as np
from studio import W,Model,SIDES,step
from motion import helper_rotations,hinges
from center import align
from color_finish import displacements,put
from color_tangents import tangents

def profile(who):
    return {
     'Upperarm':([.29,1.],[0.,0.]),
     'Forearm':([.084,.79],[.037,.56]),
     'Thigh':([.14 if who=='ms-color' else .21,.96],[0.,0.]),
     'Calf':([.16,.93],[.04,.48]),
     'Thumb':json.loads(Path(__file__).with_name('hand_profile.json').read_text()),
     'Grip':[[.666,.951,.494,1.03,.78]],
     'bendPlane':[[.065,.94,.91,.12,.94,.055],[.05,.82,.76,.08,.81,.1]]
    }

# Each row projects a joint's bind-space direction onto a perpendicular axis in
# the frame of its parent. The response is zero at rest, signed and continuous,
# including when the quaternion changes sign. No Euler angles or playback state.
terms={
 'Shoulder':[('Arm','Roll',1,2),('Arm','Swing',0,2),('Shoulder','Lift',0,1),('Shoulder','Reach',0,2),
             ('Arm','Rotate',2,1),('Arm','Raise',0,1),('Arm','Axial',2,2),('Arm','Compress',1,1)],
 'Elbow':[('ForeArm','Side',0,1),('ForeArm','Roll',2,1),('ForeArm','Depth',1,2)],
 'Wrist':[('Hand','Side',0,2),('Hand','Flex',0,1),('Hand','Roll',1,2)],
 'Digits':[(f'Hand{finger}{joint}',finger+name,src,dst)
       for finger in ('Index','Middle','Ring','Pinky')
       for joint,name,src,dst in [(1,'Base',0,1),(1,'Fist',0,0),(2,'Middle',0,0),(3,'Tip',0,0)]]
       + [('HandThumb1','Oppose',1,2),('HandThumb1','Extend',0,2),('HandThumb1','Pivot',0,1),
          ('HandThumb2','Press',0,2),('HandThumb2','Arc',0,1),('HandThumb3','Close',0,2)],
 'Hip':[('UpLeg','Flex',1,2),('UpLeg','Side',1,0),('UpLeg','Roll',0,2),('UpLeg','Open',2,0),
        ('UpLeg','Lean',0,1),('UpLeg','Raise',2,1),('UpLeg','Across',0,0),('UpLeg','Fold',2,2)],
 'Knee':[('Leg','Side',1,0),('Leg','Roll',2,0),('Leg','Depth',0,2)],
 'Ankle':[('Foot','Flex',1,2),('Foot','Side',1,0),('Foot','Roll',2,0),('Foot','Lift',1,1)],
 'Toes':[('ToeBase','Bend',1,2),('ToeBase','Side',1,0),('ToeBase','Roll',2,0),('ToeBase','Press',2,2)],
 'Waist':[(joint,level+name,i,j) for joint,level in [('Spine','Base'),('Spine1',''),('Spine2','High')]
          for name,i,j in [('Flex',1,2),('Side',1,0),('Turn',2,0)]]
}

def records():
    descriptors=[]
    for side in SIDES:
        for group,names in terms.items():
            if group=='Waist' and side=='Right':continue
            prefix=side if group!='Waist' else ''
            for joint,name,i,j in names:
                descriptors.append(dict(shape='Response'+prefix+group+name,joint=prefix+joint,axis=i,to=j))
        for group,gate,axis,loaded in [
            ('Shoulder','Arm',0,[('Arm','Across',0,2),('Arm','Drop',0,1),('Arm','Wind',2,1),
                                 ('Shoulder','Clavicle',0,2)]),
            ('Hip','UpLeg',1,[('UpLeg','Drive',1,2),('UpLeg','Lateral',1,0),('UpLeg','Twist',0,2)]),
            ('Elbow','ForeArm',0,[('Arm','Load',1,2),('ForeArm','Turn',0,1),('ForeArm','Cross',1,1)]),
            ('Knee','Leg',1,[('Leg','Turn',1,0),('Leg','Cross',0,0)])]:
            for joint,name,i,j in loaded:
                descriptors.append(dict(shape='Response'+side+group+name,joint=side+joint,axis=i,to=j,
                                        gate=side+gate,along=axis))
        for digit in ('Index','Middle','Ring','Pinky'):
            joint=side+'Hand'+digit+'2'
            descriptors.append(dict(shape='Response'+side+'Digits'+digit+'Closed',
                                    joint=joint,axis=0,to=0,gate=joint,along=0))
            descriptors.append(dict(shape='Response'+side+'Digits'+digit+'Pad',
                                    joint=joint,axis=0,to=1,gate=joint,along=0))
    return descriptors


def control_names(a,group,side):
    if group=='Pelvis':return sum([control_names(a,'Hip',s) for s in SIDES],[])
    main='ArmPose'+side if group=='Shoulder' else 'Bend'+side+group
    # Hip30 anchors the neutral interval. The spine-to-thigh line is oblique
    # at rest, so that key has to keep its original zero displacement.
    return [name for name in a.names if (name.startswith(main) or name.startswith('Response'+side+group)) and not name.endswith('Hip30')]


def rig(a):
    assert not a.profile
    align(a)
    from weights import paint_hinges,paint_web,support
    paint_hinges(a)
    paint_web(a)
    support(a)
    a.profile=profile(a.who)
    a.tag='work'
    a.features=records()
    a.settings['afterglow_upperarm_twist']=a.profile['Upperarm'][0]
    a.settings['afterglow_segment_roll']=json.dumps(a.profile,separators=(',',':'))
    a.extras['afterglow_pose_response']=json.dumps(a.features,separators=(',',':'))
    new=[row['shape'] for row in a.features]
    for side in SIDES:
        bend=next(k for k in a.bend if k['joint']==side.lower()+'forearm')
        for angle in (45,60,158):
            if any(abs(k['degrees']-angle)<.01 for k in bend['keys']): continue
            name='Bend'+side+'Elbow'+str(angle)
            new.append(name)
            bend['keys'].append(dict(shape=name,degrees=angle))
        bend['keys'].sort(key=lambda k:k['degrees'])
        knee=next(k for k in a.bend if k['joint']==side.lower()+'leg')
        for angle in (48,158):
            if any(abs(k['degrees']-angle)<.01 for k in knee['keys']):continue
            name='Bend'+side+'Knee'+str(angle)
            new.append(name)
            knee['keys'].append(dict(shape=name,degrees=angle))
        knee['keys'].sort(key=lambda k:k['degrees'])
    a.extras['afterglow_bend_correctives']=json.dumps(a.bend,separators=(',',':'))
    for kind in ['POSITION','NORMAL']:
        old=a.morphs(kind)
        a.deltas[kind]=np.pad(old,((0,len(new)),(0,0),(0,0)))
        for i,name in enumerate(new):
            if not name.startswith('Bend'): continue
            key=name[4:].rstrip('0123456789')
            angle=int(name.split(key)[1])
            available=sorted((int(n.split(key)[1]),j) for j,n in enumerate(a.names) if key in n)
            deg,j=min(available,key=lambda k:abs(k[0]-angle))
            a.deltas[kind][len(old)+i]=old[j]*min(1,angle/deg)
    a.names.extend(new)
    a.mesh['weights'].extend([0.]*len(new))
    from detail import secure
    secure(a)
    return a

def prepare(who,init=None):
    a=rig(Model(who)) if init is None else init
    a.load()
    a.n_original=len(a.m)
    angles=[15,35,45,60,65,75,80,85,95,110,115,125,130,135,145,150,155,158]
    from motion import stress_bends
    cases=[(deg,*case) for deg in (45,82,113,132,145,152,155) for case in [
          (0,0,48,35),(0,0,-56,-25),(0,75,-16,33),(0,-83,21,-24),
          (-27,-35,0,20),(25,32,10,-10),(-47,-52,17,32),(49,51,-18,-35)]]
    # Vary the pole and forearm roll together and independently. A fixed seed
    # makes the fit reproducible without sampling any of the validation frames.
    rng=np.random.default_rng(411)
    for _ in range(80):
        pole=rng.uniform(-61,61)
        cases.append((rng.uniform(115,156),pole,np.clip(pole+rng.normal()*20,-73,73),
                      rng.uniform(-38,46),rng.uniform(-40,45)))
    extra=helper_rotations(a,np.concatenate([hinges(a,angles),stress_bends(a,cases)]),a.profile)
    a.m=np.concatenate((a.m,extra),axis=0)
    a.n_hinge=len(a.m)
    a.labels.extend('hinge-'+str(v) for v in angles)
    a.labels.extend('stress-'+str(i) for i in range(len(cases)))
    from hands import independent
    fingers=independent(a)
    a.m=np.concatenate((a.m,fingers),axis=0)
    a.labels.extend('grip-'+str(i) for i in range(len(fingers)))
    from motion import compound
    a.n_grip=len(a.m)
    trial=helper_rotations(a,compound(a),a.profile)
    a.m=np.concatenate((a.m,trial),axis=0)
    a.labels.extend('reach-'+str(i) for i in range(len(trial)))
    a.angles=angles
    a.set_weights()
    return a


def write(a,tag):
    # Save data only for the body. Keep facial controls, separate meshes and accessory layers intact.
    for i,pr in enumerate(a.ps):
        sl=a.slice(i)
        weld=a.welded[sl]
        for key,field in [('POSITION',a.P),('NORMAL',a.N),('JOINTS_0',a.J),('WEIGHTS_0',a.W),('_DQS',a.D)]:
            old=pr['attributes'][key]
            original=a.g.accessor(old)
            component=a.g.gltf['accessors'][old]['componentType']
            fresh=field[sl].astype(original.dtype).reshape(original.shape)
            if not np.array_equal(fresh,original):
                pr['attributes'][key]=put(a.g,fresh,component,key=='POSITION')
        old=len(pr['targets'])
        pr['targets'].extend({} for _ in range(len(a.names)-old))
        for j,name in enumerate(a.names):
            if not name.startswith(('ArmPose','Bend','Response')):continue
            for kind,eps in [('POSITION',2.e-7),('NORMAL',.00012)]:
                vals=a.morphs(kind)[j,weld].copy()
                vals[np.max(np.abs(vals),axis=1)<eps]=0
                pr['targets'][j][kind]=displacements(a.g,vals,kind=='POSITION')
    tangents(a.g)
    (W/tag).mkdir(exist_ok=True)
    n=a.g.save(W/tag/f'{a.who}.glb')
    print(a.who,tag,len(a.names),'shape channels',n,'bytes',flush=True)

if __name__=='__main__':
    from studio import PAIR
    for who in PAIR:
        a=prepare(who)
        for group in terms:
            side='' if group=='Waist' else 'Left'
            cols=[a.names.index(k) for k in control_names(a,group,side)]
            vals=a.coefs[:a.n_original,cols]
            print(who,group,'RMS',np.sqrt(np.mean(vals**2,axis=0)).round(2),'singular',np.linalg.svd(vals,compute_uv=False).round(2))
        write(a,'center')
        del a
