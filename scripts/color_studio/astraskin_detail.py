"""Optional, isolated scan-retouch layers applied above skinAstraBest."""
import argparse
import gc
import json
import re

import cv2
import numpy as np
from atelier import Layer, PAIR, W, Glb, install, color, step
from field import atlas
from silk import pigment
from astraskin_surface import band, edge_update
from astraskin_verify import same_payload, decoded, image_id


def strap(g, join=False):
    """Correct isolated grey scan fragments in skin bordering both straps."""
    slot = 2
    bgr = pigment(g,slot)
    raw = bgr.copy()
    xyz,valid = atlas(g,slot,*raw.shape[:2])
    rough = pigment(g,slot,'rough')[...,1]
    # These are the only candidate brush strokes, in source texels. Work
    # outside the trim, exclude its antialiasing and preserve all pores.
    belt = np.s_[:311,:]
    source = raw[belt].astype('f')
    skin = ((valid[belt]>0)&(source[...,2]>85.)&(rough[belt]<165))
    guard = cv2.dilate((~skin).astype('uint8'),np.ones((5,5),'uint8'))
    y,x = np.indices(skin.shape,dtype='f')
    scores = [
        band(x,2663.,2670.,2716.,2723.)*band(y+.34*(x-2693.),194.,199.,221.,227.),
        band(x,3132.,3150.,3254.,3270.)*band(y,38.,42.,99.,107.),
        band(x,899.,912.,994.,1006.)*band(y-.11*(x-953.),66.,71.,112.,119.),
        band(x,774.,785.,908.,928.)*band(y,55.,60.,80.,88.)
    ]
    support = np.maximum.reduce(scores)*(1.-guard)
    def average(data,mass,sigma):
        weight = cv2.GaussianBlur(mass,(0,0),sigma)
        d = cv2.GaussianBlur(data*mass,(0,0),sigma)
        return d/np.maximum(weight,1.e-5)
    # The captured fragments are flat and desaturated compared with the skin.
    # Estimate the local colour using adjacent intact skin only. Correct the
    # desaturation, keeping all established light/dark variation on the arm.
    ref = skin.astype('f')
    chroma = 1.-source[...,0]/np.maximum(source[...,2],1.)
    dark = (average(chroma,ref,18.)-chroma)*ref
    leak = step((cv2.GaussianBlur(dark,(0,0),1.02)-.005)/.014)
    weight = ref*(1.-leak)
    tone = np.stack([average(source[...,i],weight,15.1) for i in range(3)],axis=2)
    lift = np.clip(tone-source,[-2.,-2.,-1.],[2.,5.,10.])
    amount = support*leak
    bgr[belt] = color(source+lift*amount[...,None]*.952)
    edit = (raw!=bgr).any(axis=2)
    assert np.all(valid[edit]) and not np.any(edit[belt]&(guard>0))
    assert np.all(rough[edit]<165) and np.all(raw[edit,2]>85)
    assert np.all(xyz[edit,1]>1420.)
    assert edit.sum()<15000
    print('retouched shoulder texels',int(edit.sum()),'original min R',int(raw[edit,2].min()),flush=True)
    proof = np.vstack([a[136:275,2597:2821] for a in (raw,bgr)])
    if not join:
        cv2.imwrite(str(W/'skinAstraCheck'/'strap-detail.png'),cv2.resize(proof,None,fx=4,fy=4))
    else:
        stitch(g,bgr,xyz,valid,slot)
    return bgr


def line(x,z):
    t = np.clip(z-49.,0.,15.)
    curve = 101.635 - .296*t + .0124*t*t - .000451*t*t*t
    curve += np.where(x<0.,1.17,0.)
    d = np.abs(x)-curve
    aa = step((d+.28)/.56)
    # The dark lip naturally rolls onto the shoulder-facing fabric.
    shade = 1.-.35*band(d,.03,.31,.47,.93)*step((60.1-z)/4.9)
    fade = step((z-56.)/6.)
    skin = np.array([53.,77.,123.])-fade[...,None]*[2.,6.,10.]
    fabric = np.array([37.,33.,31.])+fade[...,None]*[3.,3.,3.]
    expected = (1.-aa[...,None])*skin + (aa*shade)[...,None]*fabric
    return d,expected


def filtered_edge(g,bgr,slot):
    """Fit the bilinear samples exactly where one UV chart meets the next."""
    from astraskin_seams import coordinates
    samples = coordinates(g,interval=.18)
    x,y,z = samples['points'].T
    pixels = bgr.reshape(-1,3)
    for sign in (-1,1):
        near = (sign*x>90.)&(y>1493.)&(z>55.)&(z<65.)
        key = np.flatnonzero(near&(samples['mat']==[0,2]).all(1))
        key = key[np.argsort(z[key])]
        q = np.arange(56.,64.,.03125)
        u = samples['uv'][key,slot//2]*4096. - .5
        xx = np.interp(q,z[key],x[key])
        uv = np.stack([np.interp(q,z[key],v) for v in u.T],axis=1)
        base = np.floor(uv).astype(int)
        a,b = (uv-base).T
        weights = np.column_stack(((1.-a)*(1.-b),a*(1.-b),(1.-a)*b,a*b))
        idx = (base[:,0]+4096*base[:,1])[:,None] + [0,1,4096,4097]
        tex,ix = np.unique(idx,return_inverse=True)
        op = np.zeros((len(q),len(tex)))
        op[np.arange(len(q))[:,None],ix.reshape(idx.shape)] = weights
        d,expected = line(xx,q)
        amplitude = band(d,-.82,-.42,.46,.81)*band(q,56.,58.,62.1,64.)
        residual = (expected-op@pixels[tex])*amplitude[:,None]
        delta = np.linalg.solve(op.T@op+np.eye(len(tex))*.054,op.T@residual)
        pixels[tex] = color(pixels[tex]+np.clip(delta,-23.,23.))


def stitch(g,bgr,xyz,valid,slot):
    """Follow one physical edge across both UV scales, including the apron.

    At the front of each shoulder the trim crosses a UV split at a grazing
    angle. The two original colour mattes diverge by up to 0.87 mm. Use
    the measured position and first derivative either side of the split
    to interpolate a single smooth line over the intervening 15 mm.
    """
    raw = bgr.copy()
    sl = np.s_[3210:3320,:] if slot==0 else np.s_[:75,:]
    x,y,z = xyz[sl].transpose(2,0,1)
    d,expected = line(x,z)
    footprint = band(z,49.,53.,61.9,64.)*band(d,-1.48,-.95,.57,1.04)
    footprint *= (valid[sl]>0)&(y>1494.)&(y<1510.)
    col = bgr[sl].astype('f')
    w = footprint*step((np.max(np.abs(col-expected),axis=2)-2.)/6.)
    bgr[sl] = color(col + w[...,None]*(expected-col))
    change = np.any(bgr!=raw,axis=-1)
    assert np.all(valid[change]) and 0<change.sum()<3000
    print(slot,'front corner',change.sum(),'texels',flush=True)
    edge_update(bgr,raw,valid)
    filtered_edge(g,bgr,slot)


def curve_top(edge,x,xyz,sign):
    """Follow a smooth change of direction over the top of the shoulder."""
    from scipy.ndimage import gaussian_filter1d
    r = np.rint(edge).astype(int)
    dx = .5*(xyz[r+1,x,0]-xyz[r-1,x,0])*sign
    X = xyz[r,x,0]*sign+(edge-r)*dx
    z = xyz[r,x,2]
    u = np.clip((z-34.)/11.,0.,1.)
    a,b,c,d = ((101.55,.35,102.42,-.21) if sign==1 else (102.96,.195,103.66,-.194))
    goal = a*(1.-step(u)) + c*step(u) + 11.*u*(1.-u)*(b*(1.-u)-d*u)
    change = np.clip((goal-X)/np.maximum(dx,.15),-3.2,3.2)*band(z,34.,36.,43.,45.)
    return edge+gaussian_filter1d(change,1.38)


def binding(g,join=False):
    """Rejoin the broken 3–6 texel piping at the two shoulder contacts.

    The head material extends to the shoulder. A few isolated skin-coloured
    pixels cut holes in the edge of the dark trim. Reconstruct its antialiased
    profile between the intact sections. Leave all cross-chart border samples,
    thread relief, roughness, face, neck, hair and original UVs untouched.
    """
    from scipy.ndimage import gaussian_filter1d,median_filter
    bgr = pigment(g,0)
    raw = bgr.copy()
    xyz,valid = atlas(g,0,*raw.shape[:2])
    inside = cv2.erode(valid,np.ones((3,3),'uint8'))
    for sign in (1,-1):
        t = np.arange(3095,3481)
        x = t if sign==1 else 4095-t
        onset = np.argmax(raw[3180:3380,x,2]<78,axis=0)+3180
        # Subpixel estimate, in the storage direction of the atlas.
        top = raw[onset-1,x,2].astype('f')
        bottom = raw[onset,x,2].astype('f')
        edge = onset-np.clip((78.-bottom)/np.maximum(1.,top-bottom),0.,1.)
        edge = gaussian_filter1d(median_filter(edge,size=9),4.95,mode='nearest')
        if join:
            edge = curve_top(edge,x,xyz,sign)
        y = np.rint(edge)[None,:].astype(int) + np.arange(-4,9)[:,None]
        x = np.broadcast_to(x,y.shape)
        off = y-edge
        tone = raw[y,x].astype('f')
        skin = gaussian_filter1d(raw[np.rint(edge-8.).astype(int),x[0]].astype('f'),4.1,axis=0)
        hem = np.array([36.,33.,30.])
        # Keep the dark thread shadow directly below the bright skin edge.
        width = band(t,3096.,3110.,3428.,3455.)
        aa = step((off+1.49)/3.04)
        shade = 1.-.33*band(off,.18,1.7,2.35,4.53)*step((3385.-t)/60.)
        expected = (1.-aa[...,None])*skin + (aa*shade)[...,None]*hem
        weight = band(off,-2.6,-1.2,5.6,7.1)*width*inside[y,x]
        amount = weight*step((np.abs(tone-expected).max(-1)-3.)/9.)
        bgr[y,x] = color(tone+amount[...,None]*(expected-tone))
    edits = (raw!=bgr).any(-1)
    assert np.all(inside[edits]) and 0<edits.sum()<4800
    assert np.all(np.abs(xyz[edits,0])>89.) and np.all(xyz[edits,1]<1530.)
    print('inner strap edge',edits.sum(),'texels',flush=True)
    proof = np.vstack([a[3210:3302,3070:3408] for a in (raw,bgr)])
    if not join:
        cv2.imwrite(str(W/'skinAstraCheck'/'binding-detail.png'),cv2.resize(proof,None,fx=4,fy=4))
    else:
        stitch(g,bgr,xyz,valid,0)
    return bgr


def build(actor,name,join=False):
    assert re.fullmatch(r'skinAstra[A-Za-z0-9]+',name)
    source = 'skinAstraBest'
    assert name!=source
    layer = Layer(actor,name,source)
    if actor=='ms-color':
        layer.add(0,'color',binding(layer.g,join),'Shoulder binding · edge')
        layer.add(2,'color',strap(layer.g,join),'Upper arm · isolated scan fragments')
    else:
        raise ValueError(actor)
    layer.save()
    del layer
    gc.collect()
    original = Glb(W/source/(actor+'.glb'))
    g = Glb(W/source/(actor+'.glb'))
    install(g,actor,name)
    (W/name).mkdir(exist_ok=True)
    g.save(W/name/(actor+'.glb'))
    del g
    g = Glb(W/name/(actor+'.glb'))
    print('accessors unchanged',same_payload(original,g))
    files = W/'layers'/actor/name
    edits = json.loads((files/'layer.json').read_text())
    changed = {image_id(g,e['mat'],e['kind']):e['file'] for e in edits}
    for i in range(len(g.gltf['images'])):
        if i in changed:
            assert (files/changed[i]).read_bytes()==decoded(g,i)
        else:
            assert decoded(original,i)==decoded(g,i)
    print('PASS',actor,name,changed,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('actor',choices=(PAIR[1],))
    p.add_argument('--join',action='store_true')
    opt = p.parse_args()
    build(opt.actor,opt.name,opt.join)
