"""Sample both sides of matching UV/material boundaries in the model's bind space."""
import argparse

import cv2
import numpy as np
from studio import Model, PAIR, W
from atelier import data, prim, norm, color, step
from silk import pigment

SOURCES = {PAIR[0]: 'scapula21', PAIR[1]: 'exhibit'}


def coordinates(g, interval=.38, opengl=True):
    # Merge geometry in the rest pose, retaining separate attributes for each UV.
    faces, attrs = [], []
    offset = 0
    for i in range(4):
        p, uv, t = data(g, i)
        attr = prim(g, i)['attributes']
        N = g.accessor(attr['NORMAL'])
        T = g.accessor(attr['TANGENT'])
        if opengl:
            # Cycles and the physical normal bakes use green-up tangent maps.
            # A few source files stored a V-down bitangent sign. Resolve the
            # convention once per chart family instead of trusting the file.
            left,right,top = t.T
            front = np.einsum('ij,ij->i',N[left],
                              np.cross(p[right]-p[left],p[top]-p[left]))
            a,b = uv[right]-uv[left], uv[top]-uv[left]
            det = a[:,0]*b[:,1]-a[:,1]*b[:,0]
            expected = -np.sign(front*det)
            if np.sum(expected*T[left,3])<0:
                T[:,3] *= -1.
        faces.append(t + offset)
        attrs.append(np.column_stack((np.full(len(p), i), p, uv, N, T)))
        offset += len(p)
    A = np.vstack(attrs)
    T = np.vstack(faces)
    positions = A[:,1:4]
    weld = np.unique(positions.round(4), axis=0, return_inverse=True)[1].ravel()
    tri = np.vstack((T,T[:,[1,2,0]],T[:,[2,0,1]]))
    low, high = weld[tri[:,:2]].T
    flip = low > high
    tri[flip] = tri[flip][:,[1,0,2]]
    # Find exactly paired directed edges, omitting degenerate and open boundaries.
    edge = weld[tri[:,0]].astype('int64') * len(A) + weld[tri[:,1]]
    order = np.argsort(edge)
    _, start, count = np.unique(edge[order], return_index=True, return_counts=True)
    pair = tri[order[start[count == 2,None] + [0,1]]]
    pair = pair[np.any(pair[:,0,:2] != pair[:,1,:2], axis=1)]
    left, right = pair[:,0,:2], pair[:,1,:2]
    seam = (A[left[:,0],0] != A[right[:,0],0])
    seam |= np.any(np.abs(A[left,4:6] - A[right,4:6]) > 2e-5, axis=(1,2))
    pair = pair[seam]
    swap = A[pair[:,0,0],0] > A[pair[:,1,0],0]
    pair[swap] = pair[swap,::-1]
    a, b, c = [A[pair[:,:,j]] for j in range(3)]
    counts = np.ceil(np.linalg.norm((a-b)[:,0,1:4], axis=1) / interval).astype('i')
    rows = np.repeat(np.arange(len(a)), counts)
    phase = np.arange(len(rows)) - np.repeat(np.cumsum(counts) - counts, counts)
    phase = ((phase + .5) / counts[rows])[:,None,None]
    U = a[rows] + (b-a)[rows]*phase
    # Orthonormalize the interpolated frame for each side.
    N = norm(U[...,6:9])
    T = norm(U[...,9:12] - N * (U[...,9:12]*N).sum(-1,keepdims=True))
    B = np.cross(N,T)*np.sign(U[...,12:])
    return dict(mat=U[...,0].round().astype('i'), points=U[:,0,1:4], uv=U[...,4:6].astype('f'),
                n=N, t=T, b=B)


def read(g,opengl=True):
    pairs = coordinates(g,opengl=opengl)
    mat, uv = pairs['mat'], pairs['uv']
    def sample(i, kind):
        tile = pigment(g, i, kind)
        xy = uv[mat==i] * [tile.shape[1],tile.shape[0]] - .5
        # Avoid cv2.remap dimension limits.
        rows = []
        for start in range(0,len(xy),24000):
            q = xy[start:start+24000,None,:].astype('f')
            rows.append(cv2.remap(tile,q,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[:,0,:3])
        return np.vstack(rows).astype('f')
    rgb = np.zeros_like(pairs['n'])
    normal = np.zeros_like(rgb)
    rough = np.zeros(mat.shape)
    for i in range(4):
        hit = mat == i
        if not np.any(hit):
            continue
        rgb[hit] = sample(i,'color')
        rough[hit] = sample(i,'rough')[:,1]
        v = sample(i,'normal') - 127.5
        v[:,1:] *= g.gltf['materials'][i]['normalTexture'].get('scale', 1.)
        normal[hit] = norm(v[:,0:1]*pairs['n'][hit] + v[:,1:2]*pairs['b'][hit] + v[:,2:3]*pairs['t'][hit])
    pairs.update(rgb=rgb, rough=rough, normal=normal)
    return pairs


def regions(d, female):
    x,y,z = d['points'].T
    u = np.abs(x)
    m1, m2 = d['mat'].T
    skin = (np.min(d['rgb'][...,1],axis=1) > (47 if female else 91))
    skin &= (np.max(d['rough'],axis=1)<170)
    isbody = (m1==1) & (m2==1)
    for name,take in {
        'collar': (m1==0)&(m2==1),
        'shoulder': (m1==1)&(m2==2),
        'back': isbody&(z<0)&(y>896)&(u<60),
        'leg joining torso': (m1==1)&(m2==3),
        'arm': (m1==2)&(m2==2)&(u<730),
        'hand': (m1==2)&(m2==2)&(u>730),
        'leg': (m1==3)&(m2==3)&(y>=120),
        'foot': (m1==3)&(m2==3)&(y<120)
    }.items():
        yield name, take & skin


def stats(d,female,verbose=False):
    rgb = d['rgb']
    lab = cv2.cvtColor(rgb.astype('f') / 255., cv2.COLOR_BGR2Lab)
    err = np.linalg.norm(lab[:,0]-lab[:,1],axis=1)
    dn = np.degrees(np.arccos(np.sum(d['normal'][:,0]*d['normal'][:,1],axis=1).clip(-1.,1.)))
    rough = np.abs(d['rough'][:,0]-d['rough'][:,1])
    result = {}
    for name, sel in regions(d,female):
        if not sel.any():continue
        result[name] = dict(samples=int(sel.sum()))
        for kind, v in [('deltaE',err),('degrees',dn),('roughness',rough)]:
            result[name][kind] = np.percentile(v[sel],[50,95,99,100]).round(2).tolist()
        print(name, result[name])
        if verbose:
            indices = np.flatnonzero(sel)
            for kind, v in [('deltaE',err),('angle',dn)]:
                ids = indices[np.argsort(-v[indices])]
                points = []
                for idx in ids:
                    q = d['points'][idx]
                    if any(np.linalg.norm(q-pt)<36 for pt in points):continue
                    points.append(q)
                    print(kind,round(v[idx],1),q.round(1),d['rgb'][idx].round().astype(int).tolist(),
                          'uv',(d['uv'][idx]*1200).round().astype(int).tolist())
                    if len(points)>=3:break
    return result


def match_skin(L,slot,bgr,xyz,valid,guard):
    """Suppress residual colour discontinuities along exposed chart ends.

    Apply the difference between corresponding samples, keeping texture and
    shape either side. The footprint is confined to the local chart and does
    not follow the seam through different body parts.
    """
    from scipy.spatial import cKDTree
    if not hasattr(L,'_pairs'):
        L._pairs = coordinates(L.g,interval=.16)
    d = L._pairs
    x,y,z = d['points'].T
    if slot==1:
        scope = (abs(x+4.)<12.)&(y>1054.)&(y<1344.)&(z<-30.)
    elif slot==2:
        scope = abs(x)>(751. if L.f else 784.)
    else:
        scope = y<100.
    scope &= (d['mat']==slot).all(axis=1)
    xy = d['uv'][scope]*np.array([bgr.shape[1],bgr.shape[0]],'f')-.5
    points = d['points'][scope]
    # Sample slightly inside the chart where the exact edge is antialiased.
    sampled = cv2.remap(bgr,xy,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    lab = cv2.cvtColor(sampled.astype('f')/255.,cv2.COLOR_BGR2Lab)
    delta = np.linalg.norm(lab[:,0]-lab[:,1],axis=-1)
    correction = sampled.mean(1,keepdims=True)-sampled
    strength = .22+.71*step((delta-.8)/2.6)
    correction = np.clip(correction,-17.,17.)*strength[:,None,None]
    cloud = np.column_stack((xy.reshape(-1,2),points.repeat(2,axis=0)*2.5))
    values = correction.reshape(-1,3)
    r = 7
    seed = np.zeros(valid.shape,'uint8')
    col,row = np.rint(xy.reshape(-1,2)).astype(int).T
    seed[row,col]=1
    region = cv2.dilate(seed,np.ones((2*r+1,)*2,'uint8'))*valid*(1-guard)
    row,col = np.where(region)
    tree = cKDTree(cloud)
    for k in range(0,len(row),65000):
        sl = row[k:k+65000],col[k:k+65000]
        q = np.column_stack((sl[1],sl[0],xyz[sl]*2.5))
        dist,index = tree.query(q,k=4,workers=3)
        w = 1./(.12+dist**2)
        local = np.sum(w[...,None]*values[index],axis=1)/w.sum(1,keepdims=True)
        amount = step((r-dist[:,:1])/(r-1.4))
        bgr[sl] = color(bgr[sl]+amount*local)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('who',choices=PAIR)
    p.add_argument('--tag')
    p.add_argument('--out',default='skinAstraCheck')
    p.add_argument('--verbose', action='store_true')
    p.add_argument('--stored', action='store_true',help='Use verbatim GLB bitangent signs.')
    o = p.parse_args()
    assert o.out.startswith('skinAstra')
    cv2.setNumThreads(3)
    tag = o.tag or SOURCES[o.who]
    a = Model(o.who,tag,weld=False)
    d = read(a.g,opengl=not o.stored)
    stats(d,o.who==PAIR[1],o.verbose)
    (W/o.out).mkdir(exist_ok=True)
    suffix = 'stored' if o.stored else 'cycles'
    np.savez(W/o.out/f'{o.who}-{tag}-{suffix}-seams.npz',**d)
