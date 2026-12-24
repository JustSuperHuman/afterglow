"""Stabilize highly tessellated details under torso compression.
Avoid differential movement across millimetre-scale sculpted folds.
"""
import numpy as np
from studio import step,PAIR,SIDES,to_np,W
from weights import blend

def fields(a):
    x,y,z=a.p.T
    male=a.who=='mr-color'
    height=1.099 if male else 1.073
    d=np.hypot(x,(y-height)*.85)
    navel=step((.042-d)/.026)*step((z-.090)/.032)
    yield navel,['Spine','Spine1','CC_Base_Pelvis','Spine2']
    if male:
        for side,sign in zip(SIDES,(1,-1)):
            radius=np.hypot(x*sign-.118,y-1.302)
            env=step((.034-radius)/.018)*step((z-.089)/.035)
            yield env,['Spine2','CC_Base_'+side[0]+'_RibsTwist','CC_Base_'+side[0]+'_Breast','Spine1']

def secure(a,keys=True):
    mask=np.zeros(len(a.p))
    for field,names in fields(a):
        ids=np.flatnonzero(field>0)
        ix=a.first[field>.93]
        members=[a.idx[n] for n in names]
        mean=np.sum((a.J[ix][:,:,None]==members)*a.W[ix][:,:,None],axis=1).mean(0)
        mean/=mean.sum()
        target=np.tile(mean,[len(ids),1])
        blend(a,ids,names,target,field[ids],a.D[a.first[ids]])
        mask=np.maximum(mask,field)
    if keys:
        subset=np.flatnonzero(mask>0)
        for kind in ['POSITION','NORMAL']:
            a.morphs(kind)[:,subset]*=1.-mask[None,subset,None]
    a.detail_mask=mask
    return a

def test(a,group,tag):
    from surface_test import measure
    rows=np.r_[np.arange(1,806,9),np.arange(806,len(a.m),10)]
    measure(a,tag,rows,group,SIDES,'detail')
    
if __name__=='__main__':
    from bend_view import ready
    import sys
    for who in PAIR:
        a=ready(who,sys.argv[1]).load().set_weights()
        test(a,['Waist','Shoulder'],'loose')
        secure(a)
        test(a,['Waist','Shoulder'],'secure')
        del a
