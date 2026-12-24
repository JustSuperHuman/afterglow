"""Recover the anatomical landmarks of the source sculpt before adding contact response."""
from studio import *
from rig import rig, prepare, write
from weights import support
from fit import apply_patch,pathof
from motion import original
from clay import vertex_normals

def graft(a,source,exclude=('Knee','Elbow')):
    from candidate import plan
    for group in plan:
        if group in exclude:continue
        for side in (('',) if group in ('Waist','Pelvis') else SIDES):
            file=pathof(source,a)/(side+group+'.npz')
            if not file.exists():raise FileNotFoundError(file)
            apply_patch(a,file)
    return a

def transfer(a,ref,amount):
    # Preserve the exact original position of the joint, including its asymmetry.
    # Blend only at the far ends, beyond the original contact surfaces.
    old=a.p.copy()
    p=old+(ref.P[a.first]-old)*amount[:,None]
    n0=vertex_normals(old,a.f)
    n1=vertex_normals(p,a.f)
    a.N=norm(a.N+(n1-n0)[a.welded])
    a.P+=(p-old)[a.welded]
    a.p=a.P[a.first]
    a.length=np.linalg.norm(a.p[a.edges[:,0]]-a.p[a.edges[:,1]],axis=1)
    return a

def restore(a,ref,mode):
    u,y,z=ref.P[a.first].T
    dist=np.abs(np.abs(u)-a.elbow)
    height=np.abs(y-a.knee)
    elbow=step((.256-dist)/.094)*step((y-a.hh+.227)/.068)
    knee=step((.352-height)/.129)
    center=np.maximum(elbow,knee)
    # We leave the new shoulder, wrist, ankle and groin controls intact.
    target=np.maximum(elbow,knee)
    if mode!='trace':
        target=elbow*(.86 if a.who=='ms-color' else .89)+knee*(.78 if a.who=='ms-color' else .92)
    if mode in ('natural','fine','seam'):
        # Recover the neutral shapes at the junctions. Let the long bones blend into
        # their new shoulder and hip centres before either end of the rotation field.
        aa=step((.235-dist)/.137)
        bb=step((.345-height)/.153)
        target=elbow*aa*(.902 if a.who=='ms-color' else .933)+knee*bb*(.752 if a.who=='ms-color' else .867)
    transfer(a,ref,target)
    on=(center>.00001)[a.welded]
    # Retain the artist's asymmetric envelope including its tapered skin folds.
    for align in ('W','J','D'):
        data=getattr(a,align)
        data[on]=getattr(ref,align)[on]
    for rows in a.bend:
        name=rows['joint']
        if not name.endswith(('forearm','leg')) or name.endswith('upleg'):continue
        keys=next(v['keys'] for v in ref.bend if v['joint']==name)
        for kind in ('POSITION','NORMAL'):
            src=np.stack([ref.morph(k['shape'],kind)[a.first]for k in keys]).astype(np.float32)
            dst=a.morphs(kind)
            for key in rows['keys']:
                wt=skin.key_weights([k['degrees'] for k in keys],key['degrees'])
                dst[a.names.index(key['shape'])]=np.einsum('i,ijk->jk',wt.astype('f'),src)
    if mode=='trace':
        a.profile.update(original)
        a.profile.pop('bendPlane',None)
        # Pure trace is kept as a control in the comparison, with the source DQ mix.
    else:
        support(a)
        a.profile.update({
            'Upperarm':([.32,1.],[0.,0.]),
            'Forearm':([.19,.9],[.105,.656]),
            'Thigh':([.47,.979],[0.,0.]),
            'Calf':([.61,.97],[.035,.18]),
            'bendPlane':[[.037,.79,.73,.12,.79,.148],[.023,.52,.43,.055,.54,.214]]
        })
    if mode in ('natural','fine','seam'):
        a.profile.update({
            'Upperarm':([.29,1.],[0.,0.]),
            'Forearm':([.112,.828],[.048,.581]),
            'Thigh':([.255 if a.who=='ms-color' else .292,.968],[0.,0.]),
            'Calf':([.386,.962],[.053,.399]),
            'bendPlane':[[.045,.87,.816,.121,.88,.081],[.024,.66,.53,.078,.698,.137]]
        })
    a.settings['afterglow_upperarm_twist']=a.profile['Upperarm'][0]
    a.settings['afterglow_segment_roll']=json.dumps(a.profile,separators=(',',':'))
    a.tag=mode
    return a

def make(who,mode='close',source='body_d',except_groups=('Knee','Elbow')):
    a=rig(Model(who))
    ref=Model(who,'original',weld=False)
    assert ref.P.shape==a.P.shape and np.array_equal(ref.offsets,a.offsets)
    restore(a,ref,mode)
    if source:graft(a,source,except_groups)
    return a

if __name__=='__main__':
    for who in PAIR:
        for mode in sys.argv[1:] or ('trace','close'):
            a=make(who,mode,'body_c' if mode in ('trace','close') else 'body_d')
            write(a,mode)
            del a
