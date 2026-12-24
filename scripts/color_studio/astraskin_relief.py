"""Local normal repairs, leaving skin relief and garment relief independent.

Use the shared signed scale and the green-up frame of the existing maps.
A normal seam is measured after both chart samples have entered the same
physical coordinate system. The corrected direction is projected separately
into each chart's local tangent frame.
"""
import cv2
import numpy as np
from scipy.spatial import cKDTree

from atelier import color, mix, norm, step, bell
from field import atlas
from silk import pigment
from astraskin_surface import edge_update, guards, feather, band
from astraskin_seams import coordinates


def slope(pixels):
    p = pixels.astype('f') - 127.5
    return p[...,1:]/np.maximum(p[...,:1],8.)


def encode(x):
    return color(127.5+127.5*norm(np.column_stack((np.ones(len(x),'f'),x))))


def lumbar(img,xyz,valid,bgr):
    guard = guards(bgr,1,False)
    fade = feather(guard,25.)
    changed = 0
    # A 3.7-pixel low pass selects the old sculpt encoded in the chart.
    # Small, changing highlights from skin texture are retained separately.
    # The same expression is evaluated on the two sides of the atlas.
    for sl in (np.s_[:,0:1060],np.s_[:,-1060:]):
        x,y,z = xyz[sl].transpose(2,0,1)
        posterior = step((-z-20.)/29.)*band(y,1021.,1056.,1325.,1385.)
        middle = step((53.-abs(x+4.))/29.)
        mask = posterior*middle*fade[sl]*valid[sl]
        strength = mask*(.61+.195*bell(y-1127.,94.))
        sel = strength>1.e-4
        if not sel.any():continue
        v = slope(img[sl])
        low = cv2.GaussianBlur(v,(0,0),3.7)
        updated = v[sel]-strength[sel,None]*low[sel]
        img[sl][sel] = encode(updated)
        changed += int(sel.sum())
    print('lumbar normal texels',changed,flush=True)


def gather_pixels(img,uv):
    rows = []
    for start in range(0,len(uv),24000):
        q = uv[start:start+24000].astype('f')
        rows.append(cv2.remap(img,q,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE))
    return np.vstack(rows).astype('f')


def stitch(img,xyz,valid,pairs,slot,scale):
    x,y,z = pairs['points'].T
    # Stay on the independent digital charts. No ink, nails, shoes or clothing
    # share these skin regions. Only real seam mismatches receive a correction.
    region = ((abs(x)>786.) if slot==2 else (y<90.))
    region &= np.all(pairs['mat']==slot,axis=1)
    N,T,B = (pairs[k][region] for k in ('n','t','b'))
    positions = pairs['points'][region]
    uv = pairs['uv'][region]*np.array([img.shape[1],img.shape[0]],'f')-.5
    local = gather_pixels(img,uv)-127.5
    local[...,1:] *= scale
    world = norm(local[...,0:1]*N+local[...,1:2]*B+local[...,2:3]*T)
    gap = np.degrees(np.arccos(np.einsum('ij,ij->i',world[:,0],world[:,1]).clip(-1.,1.)))
    weight = .86*step((gap-3.75)/9.)+.11*step((gap-14.)/20.)
    center = norm(world[:,0]+world[:,1])
    # Where the projection is nearly parallel to the skin (web-space spikes),
    # favour the smooth geometric normal over either singular sample.
    slope_limit = step((gap-12.)/25.)*.62
    center = norm(mix(center,N[:,0],slope_limit[:,None]))
    def dot(basis):
        return np.einsum('ij,ikj->ik',center,basis)
    goal = np.stack((dot(B),dot(T)),axis=-1)/np.maximum(.25,dot(N)[...,None]*scale)
    xy = uv.reshape(-1,2)
    cloud = np.column_stack((xy,2.8*positions.repeat(2,axis=0)))
    weight = weight.repeat(2)
    goal = goal.reshape(-1,2)
    # Gather the nearest samples jointly in UV and physical coordinates. A
    # neighbouring finger can be close in the texture but distant in 3D.
    radius = 12 if slot==2 else 15
    seed = np.zeros(valid.shape,np.uint8)
    i,j = np.rint(xy[weight>0]).astype(int).T
    seed[j,i] = 1
    region = cv2.dilate(seed,np.ones((2*radius+1,)*2,'uint8'))*valid
    row,col = np.where(region)
    tree = cKDTree(cloud)
    for start in range(0,len(row),80000):
        ix = row[start:start+80000],col[start:start+80000]
        sample = np.column_stack((ix[1],ix[0],xyz[ix]*2.8))
        dist,idx = tree.query(sample,k=5,workers=3)
        factors = 1./(.46+dist**2)
        value = np.sum(goal[idx]*factors[...,None],axis=1)/np.sum(factors,axis=1,keepdims=True)
        amount = np.sum(weight[idx]*factors,axis=1)/np.sum(factors,axis=1)
        amount *= step((radius-dist[:,0])/(radius-1.95))
        edit = amount>.0005
        dst = ix[0][edit],ix[1][edit]
        base = slope(img[dst])
        img[dst] = encode(mix(base,value[edit],amount[edit,None]))
    print('chart',slot,'seam sites',len(gap),'above 18 degrees',int((gap>18.).sum()),flush=True)


def relief(L,slot):
    n = pigment(L.g,slot,'normal')
    raw = n.copy()
    xyz,valid = atlas(L.g,slot,*n.shape[:2])
    if slot==1:
        assert not L.f
        lumbar(n,xyz,valid,pigment(L.g,slot))
    else:
        if not hasattr(L,'_pairs'):
            L._pairs = coordinates(L.g,interval=.16)
        scale = L.g.gltf['materials'][slot]['normalTexture']['scale']
        stitch(n,xyz,valid,L._pairs,slot,scale)
    diff = (raw!=n).any(-1)
    assert not (diff&(valid==0)).any()
    if slot==2:assert (np.abs(xyz[diff,0])>778.).all()
    if slot==3:assert (xyz[diff,1]<100.).all()
    print(L.who,slot,'normal texels edited',int(np.count_nonzero(diff)),flush=True)
    return edge_update(n,raw,valid)
