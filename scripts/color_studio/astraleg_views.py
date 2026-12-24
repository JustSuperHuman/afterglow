"""Local-frame orthographic review of the Color legs, including the planted foot."""
import argparse
import gc
import os

os.environ.setdefault('COLOR_DEVICE','cpu')
import cv2
import numpy as np
import torch
from studio import W,PAIR,SIDES,Skin,to_np,position,complete_weights,norm
from bend_view import ready
from clay import render,vertex_normals
from setlist import programs

torch.set_num_threads(3)
cv2.setNumThreads(1)
SOURCES = dict(zip(PAIR, ('scapula21','inseamMs4')))
CAP = dict(zip(PAIR, ('formMr7','stage120')))
BASE = W/'legAstraReview'

def clips(a,cap=None,all_takes=False):
    cap=cap or CAP[a.who]
    folder=W/'perform'/cap/a.who
    slugs=[t.slug for t in programs[a.who]]+['switch']
    if all_takes:
        slugs=[f.stem for f in sorted(folder.glob('*.npz'))]
    for slug in slugs:
        with np.load(folder/(slug+'.npz')) as d:
            yield slug,d['mat'],complete_weights(a,d['mat'],d['w'])

def frame(a,side='Left',rise=.29):
    s=1 if side=='Left' else -1
    x,y,z=a.p.T
    mask=(s*x>0.) & (y<a.knee+rise)
    ids=np.flatnonzero(mask)
    lut=np.full(len(a.p),-1)
    lut[ids]=np.arange(len(ids))
    f=lut[a.f[mask[a.f].all(1)]]
    return ids,f

def plates(a,side,poses,views,px=660,geom=False):
    """Use the same local cameras through every pose, even at extreme flexion."""
    ids,f=frame(a,side,.421)
    s=1 if side=='Left' else -1
    mesh=Skin(a,ids,normals=not geom)
    mat,coefs=zip(*poses)
    mat=np.stack(mat).astype(float)
    coefs=np.stack(coefs)
    local=a.canonical(mat,side+'Leg')
    v,n=mesh.evaluate(local,coefs,not geom)
    v=to_np(v)
    n=to_np(n) if not geom else [vertex_normals(q,f) for q in v]
    colors=np.zeros(len(f))
    results=[]
    for m,source,q,r in zip(local,mat,v,n):
        h=position(m,a.jp)
        A,B,C,D=[h[a.idx[side+k]] for k in ('UpLeg','Leg','Foot','ToeBase')]
        near=norm(norm(A-B)+norm(C-B))
        above=norm(norm(A-B)-norm(C-B))
        hinge=norm(np.cross(near,above))
        world=source[a.idx[side+'Leg'],:3,:3]
        ankle=m[a.idx[side+'Foot'],:3,:3].T
        leg=m[a.idx[side+'Leg'],:3,:3].T
        toe=m[a.idx[side+'ToeBase'],:3,:3].T
        frames={
            'leg':(B-(.375*(B-C)),leg,.610,.38),
            'calf':(B-.41*(B-C),leg,.452,.44),
            'knee':(B,leg,.278,.70),
            'joint':(B+.021*world[1],world,.299,.94),
            'lower':(.5*(C+B),world,.631,.71),
            'planted':(.5*(C+D)+.025*world[1],world,.319,1.),
            'flex':(B+.036*near,np.array([hinge,above,-near]),.35,.94),
            'all':(B-.5*(B-C),leg,.746,.59),
            'ankle':(C+ankle[1]*.045+ankle[2]*.025,ankle,.230,.85),
            'foot':(C+ankle[2]*.080+ankle[1]*.031,ankle,.318,1.),
            'top':(C+ankle[2]*.081,np.array([ankle[0],ankle[2],-ankle[1]]),.315,.49),
            'toes':(D+toe[2]*.021+toe[1]*.010-s*toe[0]*.015,toe,.156,1.),
            'rays':(D+toe[2]*.004+toe[1]*.019-s*toe[0]*.016,toe,.157,1.)
        }
        cells=[]
        for key,yaw,pitch in views:
            ctr,basis,width,crop=frames[key]
            angle=np.deg2rad(yaw)
            u=basis[0]*np.sin(angle)*s+basis[2]*np.cos(angle)
            axis=u*np.cos(np.deg2rad(pitch))+basis[1]*np.sin(np.deg2rad(pitch))
            use=f
            if key in ('top','toes'):
                mask=a.p[ids,1]<(.11 if key=='top' else .087)
                use=f[mask[f].all(1)]
            img=render(q,r,use,colors[:len(use)],ctr,axis,basis[1],width,px)
            lo=round(.5*px*(1.-crop))
            cells.append(img[:,lo:px-lo])
        results.append(np.hstack(cells))
    return results

def samples(a):
    poses={'bind':(a.bind(1)[0],np.zeros(len(a.names)))}
    for slug,m,w in clips(a):
        for i in (0,18,30,55,59,89):
            poses[f'{slug}{i}']=(m[i],w[i])
    return poses

def caption(img,label):
    cv2.putText(img,label,(9,21),cv2.FONT_HERSHEY_DUPLEX,.53,(241,223,176),1,cv2.LINE_AA)
    return img

def save(a,side,poses,keys,views,folder,name,px,geom):
    tiles=plates(a,side,[poses[k] for k in keys],views,px,geom)
    img=np.vstack([caption(img,k) for k,img in zip(keys,tiles)])
    assert cv2.imwrite(str(folder/f'{a.who}-{side}-{name}.jpg'),img,[cv2.IMWRITE_JPEG_QUALITY,96])

def gallery(a,side,folder,geom=False,modes=None):
    poses=samples(a)
    modes=modes or ['rest','foot','flex','active','ankle']
    def row(name,keys,views,px):
        if name in modes:save(a,side,poses,keys,views,folder,name,px,geom)
    row('rest',['bind'],[('leg',i,0.)for i in range(0,360,45)],690)
    row('foot',['bind'],[('foot',92,7),('foot',-94,14),('top',180,0)],545)
    row('toes',['bind','lunge59'],[('toes',25,30),('toes',-65,13),('toes',105,-5)],472)
    row('rays',['bind','squat55','lunge59'],[('rays',ang,pitch)for ang,pitch in
          ((0,78),(5,26),(-66,14),(69,3))],428)
    row('joint',['squat0','squat30','squat55','lunge59'],[('joint',ang,14) for ang in (-16,30,56,96)],403)
    row('shin',['squat0','squat55'],[('lower',ang,9) for ang in (10,42,96,143)],548)
    row('planted',['squat0','squat55','lunge59'],[('planted',ang,16) for ang in (25,100,145,-93)],405)
    row('flex',['squat0','squat59','lunge59','switch59'],[('flex',ang,0) for ang in (25,88,153,263)],366)
    row('active',['squat0','squat59','lunge59','switch59'],[('leg',ang,0) for ang in (0,58,100,140,199,238,291)],480)
    row('ankle',['squat0','squat59','lunge59','switch59'],[('ankle',ang,5) for ang in (50,115,170,225,277)],358)
    row('stance',['squat59','lunge59','switch59'],[('foot',ang,10)for ang in (45,85,130,275)],425)
    if 'extreme' in modes:
        from pose_bank import bank
        m,w,labels=bank(a,'pathTrialJ')
        keys=[f'test/holdout/{n}' for n in (624,626,633,636)]
        for key in keys:
            idx=labels.index(key)
            poses[key]=(m[idx],w[idx])
        row('extreme',keys,[('foot',ang,12)for ang in (-91,-20,45,96)],387)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag',default='legAstraBase',nargs='?')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--sides',choices=SIDES,nargs='+',default=['Left'])
    p.add_argument('--modes',nargs='+')
    p.add_argument('--geom',action='store_true')
    opt=p.parse_args()
    out=BASE/(opt.tag+('-geom' if opt.geom else ''))
    out.mkdir(parents=True,exist_ok=True)
    for who in ([opt.who] if opt.who else PAIR):
        tag=SOURCES[who] if opt.tag=='legAstraBase' else opt.tag
        a=ready(who,tag)
        for side in opt.sides:
            print('review',who,side,tag,flush=True)
            gallery(a,side,out,opt.geom,opt.modes)
        del a
        gc.collect()
