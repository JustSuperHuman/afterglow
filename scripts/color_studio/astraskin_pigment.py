"""Local pigment and texture repairs for Mr Color and Ms Color.

All decisions are made on each source atlas in the undeformed mesh's physical
coordinates. The maps remain attached to their original UVs. The same filters
therefore work independently of pose, camera and illumination.
"""
import cv2
import numpy as np

from atelier import bell, color, mix, step
from field import atlas
from silk import pigment
from astraskin_seams import match_skin
from astraskin_surface import (
    band, edge_update, feather, guards, microband, pigment_grain, separate,
    tone_fields, transfer,
)


def body(q):
    x,y,z = q.T
    u = abs(x+4.)
    # The posterior median furrow is modelled in the silhouette. Let its
    # illumination change with the exercise instead of drawing it in place.
    post = step((-z-17.)/34.)*band(y,1025.,1053.,1333.,1364.)
    median = post*step((50.-u)/27.)
    ribs = post*band(u,11.,35.,99.,144.)*band(y,1125.,1172.,1279.,1330.)
    # Blend the two vertical edges of the old abdominal transfer. Retain the
    # lower midline, umbilicus and the central trail of individual hairs.
    side = band(y,1019.,1042.,1158.,1232.)*step((u-58.)/53.)
    lateral = side*band(z,-62.,-15.,79.,121.)
    groin = side*band(z,37.,83.,118.,147.)
    flank = np.maximum.reduce((lateral*.78,groin*.41))
    waist = step((u-100.)/31.)*band(z,-39.,-1.,64.,99.)*band(y,1020.,1034.,1070.,1124.)
    amount = np.maximum.reduce((median*.77,ribs*.27,flank,waist*.91))
    wide = .32+.21*median+.12*waist
    detail = .90-.13*lateral
    return amount, wide, detail


def arms(q,female):
    x,y,z = q.T
    u = abs(x)
    if female:
        # The darker pigment of the elbows is part of the character. Reduce
        # only the centre of the doubled shadow carried by the skin map.
        elbow = band(u,391.,452.,494.,551.)*step((21.-z)/42.)
        return .41*elbow, .87, 1.
    # The original arm islands include parallel dark paint strokes from the
    # elbow to the wrist. Use a broad veil on their extensor side and retain
    # the warmer variation of the flexors and the heel of the palm.
    rear = step((16.-z)/50.)
    outer = step((y-1413.)/42.)
    triceps = band(u,293.,376.,485.,574.)*(.18+.82*rear)*(.43+.57*outer)
    elbow = band(u,358.,442.,537.,616.)*(.65+.35*rear)
    forearm = band(u,456.,531.,713.,771.)*(.79+.21*outer)
    wrist = band(u,690.,737.,767.,810.)
    amount = np.maximum.reduce((.75*triceps,.89*elbow,.943*forearm,.52*wrist))
    wide = .27+.18*forearm+.12*elbow
    detail = .92-.25*elbow+.29*bell(u-507.,36.)*bell(z+89.,24.)
    return amount, wide, detail


def legs(q,female):
    x,y,z = q.T
    if female:
        knee = band(y,368.,440.,538.,625.)
        patella = step((z-20.)/60.)
        # Keep a little more native depth in the popliteal crease.
        return knee*(.21+.28*patella),.93,1.
    rear = step((48.-z)/67.)
    front = step((z-51.)/54.)
    # The sharp lateral quadriceps and hamstring lines cross both the thigh
    # and the moving knee. Keep the joint tint and genuine patellar wrinkles.
    # Carry the lateral correction to the edge of the trim. The top of the
    # garment slopes several centimetres across the two outer leg islands.
    thigh = band(y,518.,574.,818.,852.)
    behind = band(y,410.,467.,723.,832.)*rear
    patella = band(y,424.,473.,550.,601.)*front
    lower = band(y,77.,143.,458.,523.)
    knee = band(y,439.,483.,581.,630.)
    ankle = band(y,42.,66.,116.,181.)
    amount = np.maximum.reduce((.948*thigh,.87*behind,.91*lower,.848*knee,.61*ankle))
    amount *= 1.-.58*patella
    wide = .35+.16*thigh+.08*lower+.11*behind
    detail = .83-.49*behind+.17*patella
    return amount, wide, detail


def fold_mask(img,slot):
    """Isolate non-skin flecks on the old oblique scan above the waistband."""
    h,w = img.shape[:2]
    damage = np.zeros((h,w),np.uint8)
    if slot != 1:
        return damage
    for u,v,rx,ry in [(290.9,699.7,4.1,3.),(324.3,700.9,4.2,3.2)]:
        pos = tuple(np.rint([u*w/1200,v*h/1200]).astype(int))
        rad = tuple(np.rint([rx*w/1200,ry*h/1200]).astype(int))
        cv2.ellipse(damage,pos,rad,0,0,360,1,-1)
    return damage


def restore_folds(img,damage):
    # Inpaint from the intact skin ring only. Correcting before the frequency
    # split avoids retaining the bright edge of a fleck as pore detail.
    bx,by,bw,bh = cv2.boundingRect(damage)
    if not bw:return
    sl = np.s_[by-28:by+bh+28,bx-28:bx+bw+28]
    weight = 1.-damage[sl].astype('f')
    total = cv2.GaussianBlur(weight,(0,0),8.1)
    low = cv2.GaussianBlur(img[sl]*weight[...,None],(0,0),8.1)/np.maximum(total,.001)[...,None]
    img[sl][damage[sl]>0] = color(low[damage[sl]>0])


def webs(img,valid,slot,female):
    """Catch singular bright and dark scan edges between the fingers."""
    if slot != 2:return
    h,w = valid.shape
    for u,v,rx,ry in [(51,1058,9,9),(116,1055,10,10),(174,1046,12,12),
                      (251,1056,11,11),(455,1058,11,11),(495,1051,10,10),
                      (708,1051,10,10),(747,1054,10,10),(809,997,13,13),
                      (948,1059,10,10),(1026,1047,12,12),(1086,1056,10,10),
                      (1145,1059,10,10)]:
        x,y,r,s = np.rint(np.array([u,v,rx,ry])*w/1200).astype(int)
        sl = np.s_[y-s:y+s,x-r:x+r]
        src = img[sl].astype('f')
        weight = valid[sl].astype('f')
        # Estimate the expected skin from the interior on this side of the
        # UV chart. A second fit omits the scan's specular pinpoints.
        def mean(weight):
            total = cv2.GaussianBlur(weight,(0,0),7.3)
            return cv2.GaussianBlur(weight[...,None]*src,(0,0),7.3)/np.maximum(.001,total[...,None])
        estimate = mean(weight)
        delta = np.abs(src-estimate).max(-1)
        refined = mean(weight*(1.-.95*step((delta-6.)/18.)))
        j,i = np.indices((2*s,2*r),dtype='f')
        rim = step((1.-np.hypot((i-r)/r,(j-s)/s))/.36)
        lift = step((delta-7.)/14.)*rim*weight
        img[sl] = color(mix(src,refined,lift[...,None]*.86))


def stroke_edges(bgr):
    """Identify sharp aligned paint edges in the old arm and thigh transfer."""
    channel = cv2.GaussianBlur(bgr[...,1].astype('f'),(0,0),.95)
    dx = cv2.Sobel(channel,cv2.CV_32F,1,0,scale=.125)
    edge = np.abs(cv2.GaussianBlur(dx,(3,21),sigmaX=.9,sigmaY=4.9))
    score = step((edge-1.14)/1.36)
    _,labels,stats,_ = cv2.connectedComponentsWithStats((score>.04).astype('uint8'))
    keep = (stats[:,4]>125)&(stats[:,3]>48)
    keep[0] = False
    hit = cv2.dilate(score*keep[labels],np.ones((9,7),'uint8'))
    return cv2.GaussianBlur(hit,(0,0),1.54)


def hem_contact(bgr,xyz,valid):
    """Restore a blown-out square and two pinholes at the right shorts cuff.

    The hem curves vertically across the defect. Interpolate from the intact
    skin at the same distance below the trim, keeping its contact shading.
    """
    yy = np.arange(78)
    xx = np.arange(1186,1327)
    pixels = bgr[149:186,xx]
    skin = (pixels[:,:,2]>135)&(pixels[:,:,1]>92)
    assert skin.any(0).all()
    y0 = 149+np.argmax(skin,axis=0)
    y = y0[None,:]+yy[:,None]
    x = np.broadcast_to(xx,y.shape)
    skin_values = bgr[y,x].astype('f')
    left = np.median(skin_values[:,xx<1209],axis=1,keepdims=True)
    right = np.median(skin_values[:,xx>1301],axis=1,keepdims=True)
    expected = mix(left,right,step((x-1201.)/109.).astype('f')[...,None])
    q = xyz[y,x]
    expected += .73*pigment_grain(q.reshape(-1,3)).reshape(q.shape)
    target = band(x,1209.,1218.,1282.,1299.)*step((74.-(y-y0))/21.)
    # The bright square begins on the very first skin row. Preserve partial
    # garment coverage while suppressing the few bright edge samples.
    first = band(x,1243.,1248.,1269.,1274.)*step((skin_values[...,2]-168.)/21.)
    target *= valid[y,x]*np.maximum(step((y-y0)/2.5),first)
    critical = target>.999
    assert critical.any() and (np.min(y[critical])>162)
    bgr[y,x] = color(mix(skin_values,expected,target[...,None]))
    print('cuff left edge, chips and highlight',
          [bgr[j,i].tolist() for i,j in [(1216,170),(1234,184),(1220,204),(1258,182)]],flush=True)


def repair(L,slot,scale=1.):
    female = L.f
    bgr = pigment(L.g,slot)
    raw = bgr.copy()
    h,w = bgr.shape[:2]
    assert (h,w)==(4096,4096) and bgr.shape[-1]==3
    xyz,valid = atlas(L.g,slot,h,w)
    if not female and slot==3:
        hem_contact(bgr,xyz,valid)
    guard = guards(bgr,slot,female)
    protected = bgr[guard>0].copy() if slot==3 and not female else None
    if not female and slot==1:
        spots = fold_mask(bgr,slot)
        guard[spots>0] = 0
        restore_folds(bgr,spots)
    permit = (valid>0)&(guard==0)
    if not female:
        # Avoid low-alpha ink and the central hair field in the reconstruction.
        if slot==1:
            permit &= ((abs(xyz[...,0]+4.)>61.)|(xyz[...,2]<60.))
        permit &= bgr[...,2]>135
    else:
        permit &= bgr[...,2]>74
    near,far = tone_fields(xyz,bgr,permit,(10.4,35.2 if not female else 50.),slot)
    fade = feather(guard,21. if slot==1 else 8.)
    if slot==3 and not female:
        # The top boundary of the legs joins the shorts on the torso atlas.
        # Keep that pair of existing texel rows in exact registration.
        border = cv2.distanceTransform(valid[:505],cv2.DIST_L2,5)
        fade[:505] *= (1.-step((xyz[:505,:,1]-714.)/55.)*
                      (1.-step((border-3.)/16.)))
    grain = microband(bgr,permit,4.2 if female else 1.17)
    if not female:
        medium = microband(bgr,permit,4.2)-grain
        edges = stroke_edges(bgr) if slot in (2,3) else None
    for start in range(0,h,88):
        sl = slice(start,start+88)
        hit = permit[sl]
        if not hit.any():continue
        q = xyz[sl][hit]
        wgt,wide,detail = (body(q) if slot==1 else (arms(q,female) if slot==2 else legs(q,female)))
        amount = np.minimum(wgt*scale,1.) * fade[sl][hit]
        edit = amount>.0001
        if not edit.any():continue
        sites = hit.copy()
        sites[hit] = edit
        q = q[edit]
        a = amount[edit,None]
        values = bgr[sl][sites].astype('f')
        residual = grain[sl][sites]
        pts = q if slot!=3 else separate(q)
        target = mix(near(pts),far(pts),wide[edit,None] if isinstance(wide,np.ndarray) else wide)
        if female:
            # Change only the broad shadow. Keep the fine hue and wrinkling.
            lift = target - (values-residual)
            strength = step((lift[:,2]-.6)/4.)
            final = values+np.clip(lift,-3.,26.)*a*strength[:,None]
        else:
            # Keep a second, wider texture band at joint creases. A narrow
            # high pass by itself loses the tiny folds over the olecranon.
            texture = detail[edit,None]
            micro = np.clip(residual,-13.,8.)*texture
            mid = np.clip(medium[sl][sites],-8.,6.)*(texture**2*.66)
            if edges is not None:
                domain = (band(abs(q[:,0]),459.,539.,710.,758.) if slot==2
                          else band(q[:,1],126.,220.,773.,815.))
                attenuation = 1.-.916*domain[:,None]*edges[sl][sites,None]
                micro *= attenuation
                mid *= attenuation
            target += micro+mid+pigment_grain(q)
            final = mix(values,target,a)
        bgr[sl][sites] = color(final)
    webs(bgr,(valid>0)&(guard==0),slot,female)
    match_skin(L,slot,bgr,xyz,valid,guard)
    if protected is None:protected = raw[guard>0]
    assert np.array_equal(protected,bgr[guard>0]), 'changed protected art'
    if not female:
        ink = transfer(slot)
        assert np.array_equal(raw[ink],bgr[ink]), 'changed artist transfer'
    diff = np.abs(raw.astype('int16')-bgr).max(-1)
    assert not ((diff>0)&(valid==0)).any()
    print(L.who,slot,'skin texels edited',int(np.count_nonzero(diff)),
          'change p50 p95 p99 max',np.percentile(diff[diff>0],[50,95,99,100]).round(1),
          'protected',int(guard.sum()),flush=True)
    edge_update(bgr,raw,valid)
    return bgr
