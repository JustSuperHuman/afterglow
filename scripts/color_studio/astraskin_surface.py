"""Small bind-space filters shared by the two Color character material passes.

The map border is not a physical feature.  Sample the same world-space colour
field from both sides, regardless of UV scale, chart rotation or handedness.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from numba import njit, prange, set_num_threads

from atelier import ROOT, step
from field import noise, gutter

cv2.setNumThreads(3)
set_num_threads(3)


def band(x, lo, a, b, hi):
    return step((x-lo)/(a-lo))*step((hi-x)/(hi-b))


def transfer(slot):
    """Original multiply layers in the artist's 4K UV layout."""
    tile = {1:'Body',2:'Arm',3:'Leg'}[slot]
    path = ROOT/'assets/characters/mr-color/hybrid/tex'/(tile+'_tattoo.png')
    values = cv2.imread(str(path),cv2.IMREAD_COLOR)
    assert values is not None and values.shape == (4096,4096,3)
    lowest = values.min(-1)
    support = lowest<255
    if slot==2:
        # The photo transfer's empty white paper is a constant 254. Preserve
        # even the faintest distinct brush mark and a further three texels.
        support[1730:3000,2140:] = lowest[1730:3000,2140:]<254
    return support


def design(bgr, slot, female):
    """Explicit guards around the lettering, brush work and coloured transfers.

    Drawing coordinates are in the 1200 x 1200 art proofs. The rose/stem and
    its detached brushstroke are one protected region. A colour key also
    protects isolated ink and fine outlines between and around the designs.
    """
    h,w = bgr.shape[:2]
    art = np.zeros((h,w),np.uint8)
    def protect(*xy):
        p = np.rint(np.asarray(xy,dtype='f')*[w/1200.,h/1200.]).astype('int32')
        cv2.fillPoly(art,[p],1)
    if female:
        if slot == 1:
            protect((504,174),(689,174),(689,269),(504,269))
            protect((700,838),(763,838),(763,898),(700,898))
        return art
    if slot == 1:
        protect((0,94),(186,94),(186,247),(0,247))
        protect((1010,92),(1200,92),(1200,249),(1010,249))
        protect((372,88),(589,88),(589,247),(372,247))
    elif slot == 2:
        protect((0,0),(1200,0),(1200,127),(1045,127),(1015,280),
                (843,280),(823,130),(0,130))
        # Reserve every colour and the fine black outline of the pineapple.
        protect((733,665),(757,648),(755,577),(809,559),(827,529),
                (868,552),(884,573),(923,572),(920,599),(881,678),
                (895,716),(848,785),(838,806),(800,825),(779,844),
                (747,848),(704,823),(708,793),(732,781),(753,768))
    # Preserve AA pixels around the strokes and work into skin between them.
    art[transfer(slot)] = 1
    key = (bgr[...,1] < 82) | (bgr[...,2]<95)
    art[key] = 1
    return cv2.dilate(art,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))


def guards(bgr, slot, female):
    art = design(bgr,slot,female)
    # Include the stitched garment edges and their antialiased contacts.
    if slot==1 or (slot==3 and not female) or (slot==2 and female):
        fabric = (bgr[...,2]<83 if female else bgr[...,2]<135)
        if slot == 2:
            fabric[840:]=False
        if slot == 3:
            fabric[535:]=False
        if slot == 1 and female:
            # Fabric patches include the gold brand motif and facing.
            fabric[:1440] |= (bgr[:1440,:,1] >= 113)
        if slot == 3 and not female:
            fabric[:420] |= (bgr[:420,:,0]<65)
        art |= cv2.dilate(fabric.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15)))
    return art


def feather(guard, px):
    d = cv2.distanceTransform(1-guard,cv2.DIST_L2,5)
    return step(d/px).astype('f')


def edge_update(out, raw, mask):
    # Extend only the new interior texels into the mipmap apron, preserving
    # every byte of all unrelated charts and their original gutters.
    border, interior = gutter(mask,18)
    src = raw.reshape(-1,raw.shape[2])
    dst = out.reshape(-1,out.shape[2])
    changed = np.any(src[interior] != dst[interior],axis=1)
    dst[border[changed]] = dst[interior[changed]]
    return out


def microband(bgr,valid,sigma=1.18):
    """Isolate captured sub-millimetre relief in pigment space, excluding inks."""
    w = valid.astype(np.float32)
    total = cv2.GaussianBlur(w,(0,0),sigma)
    mean = cv2.GaussianBlur(w[...,None]*bgr,(0,0),sigma)
    mean /= np.maximum(total,.001)[...,None]
    return bgr - mean


@njit(cache=True)
def _deposit(grid,lo,inv,q,col,weight):
    for j in range(len(q)):
        xx = (q[j,0]-lo[0])*inv
        yy = (q[j,1]-lo[1])*inv
        zz = (q[j,2]-lo[2])*inv
        x,y,z = int(xx),int(yy),int(zz)
        a,b,c = xx-x,yy-y,zz-z
        for dx in range(2):
            for dy in range(2):
                for dz in range(2):
                    wt = (a if dx else 1-a)*(b if dy else 1-b)*(c if dz else 1-c)*weight[j]
                    for k in range(3):
                        grid[x+dx,y+dy,z+dz,k] += wt*col[j,k]
                    grid[x+dx,y+dy,z+dz,3] += wt


@njit(cache=True,parallel=True)
def _gather(grid,lo,inv,q):
    result = np.zeros((len(q),3),np.float32)
    for j in prange(len(q)):
        xx = (q[j,0]-lo[0])*inv
        yy = (q[j,1]-lo[1])*inv
        zz = (q[j,2]-lo[2])*inv
        nx,ny,nz,nc = grid.shape
        x = min(max(int(xx),0),nx-2)
        y = min(max(int(yy),0),ny-2)
        z = min(max(int(zz),0),nz-2)
        a = min(max(xx-x,0.),1.)
        b = min(max(yy-y,0.),1.)
        c = min(max(zz-z,0.),1.)
        mass = 0.
        for dx in range(2):
            for dy in range(2):
                for dz in range(2):
                    wt = (a if dx else 1-a)*(b if dy else 1-b)*(c if dz else 1-c)
                    mass += wt*grid[x+dx,y+dy,z+dz,3]
                    for k in range(3):
                        result[j,k] += wt*grid[x+dx,y+dy,z+dz,k]
        for k in range(3):
            result[j,k] /= max(mass,1.e-9)
    return result


@dataclass
class Tone:
    """Area-weighted normalized colour field in millimetres, sampled on skin."""
    lo: np.ndarray
    inv: float
    field: np.ndarray

    def __call__(self,q):
        return _gather(self.field,self.lo,self.inv,q)


def tone_fields(xyz,bgr,permit,scales,slot):
    # Integrate the source area (the local UV Jacobian), so stretched UVs and
    # low-density charts do not pull the average away from adjacent skin.
    q = xyz[1:-1:3,1:-1:3]
    u = xyz[1:-1:3,2::3]-xyz[1:-1:3,:-2:3]
    v = xyz[2::3,1:-1:3]-xyz[:-2:3,1:-1:3]
    a = np.linalg.norm(np.cross(u,v),axis=-1)
    take = permit[1:-1:3,1:-1:3] & (a>.001) & (a<2.9)
    pts = np.ascontiguousarray(q[take])
    weight = np.clip(a[take],.028,.74).astype('f')
    col = bgr[1:-1:3,1:-1:3][take]
    if slot==3:
        # Separate the inner thighs by extra space in the temporary grid.
        # This protects asymmetric details without changing either UV chart.
        pts = separate(pts)
    pitch = np.float32(min(4.,min(scales)/2.9))
    inv = np.float32(1./pitch)
    lo = pts.min(0) - 4.*pitch
    dims = (np.ceil((pts.max(0)-lo)*inv)+6).astype(int)
    density = np.zeros((*dims,4),dtype='f')
    _deposit(density,lo,inv,pts,col,weight)
    return [Tone(lo,inv,gaussian_filter(density,[r*inv]*3+[0.],mode='constant',truncate=3.5))
            for r in scales]


def separate(q):
    pt = q.copy()
    pt[:,0] += np.where(q[:,0]>0,90.,-90.)
    return pt


def pigment_grain(q):
    # Match the existing dermis field. The substrate roughness, pores and tiny
    # colour changes remain correlated, including across the UV boundaries.
    vascular = .61*noise(q,21.52,91)+.59*noise(q,9.8,92)+.43*noise(q,4.27,93)
    grain = .77*noise(q,3.043,7)+.63*noise(q,1.612,32)
    speck = noise(q,.429,48)
    spot = step((.74*noise(q,1.05,19)+.51*speck+.28*grain-1.75)/1.06)
    tissue = 1.54*vascular+1.96*grain+.47*speck-10.9*spot
    blood = .87*vascular+.42*grain
    return tissue[:,None]+blood[:,None]*np.array([-1.18,-.84,.93],'f')
