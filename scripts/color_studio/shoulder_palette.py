"""Unify shoulder material charts and remove stray transfer registration marks."""
from silk import *
from pectoral_skin import band
import argparse

def registration(image):
    # The lettering, underline and three punctuation marks are five separate
    # components. Preserve their antialiasing by a fixed two-pixel guard.
    area=image[320:865,1430:2015,:3]
    bits,ids,stats,center=cv2.connectedComponentsWithStats((area[...,1]<97).astype(np.uint8),connectivity=8)
    keep=np.where(stats[:,4]>=64)[0][1:]
    assert len(keep)==5,(len(keep),stats[keep])
    design=np.isin(ids,keep).astype('uint8')
    ink=cv2.dilate(design,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    y,x=np.indices(ids.shape)
    dots=(ids>0)&~design.astype(bool)&((x>496)|(y>376))
    # Fill from immediately neighbouring skin, retaining the narrow gap
    # below the descender of the g.
    bad=cv2.dilate(dots.astype('uint8'),np.ones((3,3),np.uint8))>0
    mask=bad&(ink==0)
    weight=((design==0)&(ink==0)&~bad).astype('f')
    filled=cv2.GaussianBlur(weight[:,:,None]*area,(17,17),2.61)
    filled/=cv2.GaussianBlur(weight,(17,17),2.61).clip(.001)[:,:,None]
    source=area.copy()
    area[mask]=color(filled[mask])
    assert np.array_equal(area[ink>0],source[ink>0])
    print('removed',len(np.unique(ids[dots])),'registration fragments, untouched ink texels',int(ink.sum()),flush=True)
    return ink>0

def shoulder_field(p,b,amount):
    x,y,z=p.T
    u=np.abs(x+4.16)
    # Follow the entire seam over the cap to the upper axillary rim.
    top=band(u,94.,142.,211.,255.)*step((y-1412.)/49.)*band(z,-104.,-62.,32.,96.)
    base=band(u,121.,169.,219.,264.)*band(y,1245.,1320.,1416.,1465.)*band(z,4.,45.,142.,179.)
    fold=band(u,149.,201.,235.,296.)*band(y,1284.,1340.,1386.,1432.)*band(z,-71.,1.,112.,153.)
    # Preserve scanned haemoglobin variation away from the chart boundaries.
    coverage=np.maximum.reduce([top,base,fold])
    red=b[:,2];green=b[:,1];blue=b[:,0]
    clean=step((green-70.)/45.)*step((blue-39.)/41.)*step((red-110.)/57.)
    weight=coverage*clean
    on=weight>1.e-5
    if not on.any():return b
    q=np.ascontiguousarray(p[on])
    upper=step((q[:,1]-1344.)/128.)
    front=step((q[:,2]-19.)/80.)
    outer=step((np.abs(q[:,0])-146.)/95.)
    vein=.61*noise(q,21.52,91)+.59*noise(q,9.8,92)+.43*noise(q,4.27,93)
    spot=.77*noise(q,3.043,7)+.63*noise(q,1.612,32)
    cutis=noise(q,.694,177)
    small=noise(q,.317,631)
    speck=noise(q,.429,48)
    pore=step((cutis+.32*small-.73)/1.51)**2
    freckle=step((.74*noise(q,1.05,19)+.51*speck+.28*spot-1.75)/1.06)
    value=1.31*vein+1.51*spot+.71*small+.64*speck-5.71*pore-15.84*freckle
    value+=.93*noise(q,38.4,83)+1.2*upper+front*(1.99+upper*(6.7+3.8*outer))
    value-=3.6*bell(q[:,1]-1346.,49.)*bell(q[:,2]-35.,51.)
    blood=vein*.88+.42*spot+outer*.71
    skin=np.array([103.,134.,197.7],'f')+value[:,None]+blood[:,None]*np.array([-.87,-.58,1.],dtype='f')
    b[on]=mix(b[on],skin,np.minimum(weight[on]*amount,1.)[:,None])
    return b
def run(opt):
    L=Layer(PAIR[0],opt.name,opt.source)
    for mat in (1,2):
        b=pigment(L.g,mat)
        raw=b.copy()
        h,w=b.shape[:2]
        xyz,valid=atlas(L.g,mat,h,w)
        for k in range(0,h,88):
            sl=slice(k,k+88)
            x,y,z=xyz[sl].transpose(2,0,1)
            m=(valid[sl]>0)&(y>1232.)&(abs(x)<311.)
            if not m.any():continue
            b[sl,:,:3][m]=color(shoulder_field(xyz[sl][m],b[sl,:,:3][m].astype('f'),opt.strength))
        if mat==1:
            b[320:865,1430:2015]=raw[320:865,1430:2015]
            registration(b)
        edge=gutter(valid,16)
        dilate(b,edge)
        diff=np.abs(b[:,:,:3].astype('i2')-raw[:,:,:3]).max(2)
        if mat==1:diff[320:865,1430:2015]=0
        print('changed pixels',np.count_nonzero((diff>0)&(valid>0)), 'dark ink',np.count_nonzero((diff>0)&(raw[:,:,1]<70)&(valid>0)),flush=True)
        assert not ((diff>0)&(raw[:,:,1]<70)&(valid>0)).any()
        L.add(mat,'color',b,('Thorax'if mat==1 else 'Arms')+' · pigment and artwork')
        del xyz,valid,raw,b,diff,edge
        gc.collect()
    L.save()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--source',default='atelierMr7')
    p.add_argument('--strength',type=float,default=1.08)
    run(p.parse_args())
