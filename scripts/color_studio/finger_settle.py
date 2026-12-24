"""Keep tracked hand poses intact inside their usable range. Study extended
webbing, fingertip contact and thumb opposition on exact skinned surfaces.
"""
from studio import *
from hands import inputs,articulate,joint_ids,sheet
from cycle_eval import Reader
from batched_response import coefficients
from barrier import record,Surface,set_num_threads
from surface_test import region
from bend_view import ready
from collections import Counter
from finger_contact import pads
import argparse,time,torch

def defaults(who):
    # Kinematic controls are in degrees, except lateral quaternion components.
    return [.029,.026, 209.,205., 85.,19., .20,.62, .47, .78]

def soften(x,n):
    # Smoothly transfer the portion past the usable motion to an opening.
    t=np.maximum(x,0.)
    return t-n*np.tanh(t/n)

def contour(a,side,d,config):
    lateral,band,idx,pinky,hinge,cap,tip,mp,ring,pad=config[:10]
    limit,middle,knuckle=config[10:13] if len(config)>10 else [0.,0.,0.]
    v=d.copy()
    # Common-mode deviation of middle and ring knuckles can pull the
    # palm web sideways even when there is no reversal of finger order.
    core=.5*(v[:,1,0,1]+v[:,2,0,1])
    move=np.sign(core)*soften(abs(core)-lateral,band)
    if limit:move=limit*np.tanh(move/limit)
    v[:,:4,0,1]-=move[:,None]
    # Correct over-closure at the base and tip. Let the middle knuckle
    # lead a normal grip, and the fingertip lead the release.
    angle=-2.*np.rad2deg(np.arcsin(v[:,:4,:,2].clip(-.999,.999)))
    over=soften(angle[:,:,1]-hinge,cap)
    flex=angle.copy()
    if limit:
        over=7.4*np.tanh(over/7.4)
        over[:,:3]*=.45
        over[:,3]+=knuckle*soften(angle[:,3,1]-86.,10.)
    flex[:,:,1]-=over
    closeness=np.maximum(0.,angle[:,:,0]-.1*angle[:,:,1])
    metric=flex.sum(2)+.35*(angle[:,:,1]-90.)+.13*(angle[:,:,2]-45.)
    crowd=soften(metric-np.array([idx,227.,226.,pinky]),7.8)*step((closeness-9.)/22.)
    flex[:,:,0]-=mp*crowd
    flex[:,:,2]-=tip*crowd
    # Side-by-side extensor webs need a little of the neighbour's motion
    # where one proximal joint bends and the other finger stays behind.
    curl=angle[:,:,0]
    cross=.5*(curl[:,1]+curl[:,3])-curl[:,2]
    delta=ring*soften(abs(cross)-14.,18.)*np.sign(cross)
    flex[:,2,0]+=delta
    flex[:,1,0]-=.28*delta
    flex[:,3,0]-=.15*delta
    v[:,:4,:,2]=-np.sin(.5*np.deg2rad(flex))
    if middle:
        key=side+'MiddlePad'
        if key not in a.profile:
            from finger_contact import fit_pads
            a.profile[key]=fit_pads(a,side,1)
        # The index and middle finger may touch the same thumb pad.
        alt=v.copy();alt[:,0]=v[:,1]
        result=pads(alt,a.profile[key],slack=middle)[0]
        v[:,4]=result[:,4]
    if pad and side+'Pad' in a.profile:
        v=pads(v,a.profile[side+'Pad'],slack=pad)[0]
    if len(config)>13 and middle:
        alt=v.copy();alt[:,0]=v[:,1]
        v[:,4]=pads(alt,a.profile[key],slack=middle)[0][:,4]
        v=pads(v,a.profile[side+'Pad'],slack=pad)[0]
    return v

def move(a,m,config):
    M=m.copy()
    for side in SIDES:
        d=inputs(a,m,side)
        z=contour(a,side,d,config)
        rows=np.flatnonzero((abs(d-z)>1.e-7).any((1,2,3)))
        if len(rows):M[rows]=articulate(a,M[rows],side,z[rows])
    return M

def corpus(a,o,side):
    D=Reader(a,o.bank)
    if o.rows:return D,np.unique(np.array(o.rows))
    if o.movie:
        return D,np.arange(len(D.store))[::o.stride]
    study='through100'if a.who=='mr-color'else'full100b'
    d=np.load(W/'metrics'/f'{a.who}-trial52-set100-{study}.npz')
    group=d['parts'][d['pair']]
    sel=(group==side[0]+'hand').all(1)
    rows=np.unique(d['rows'][sel])
    active=np.unique(np.r_[rows,rows[::3]+5,rows[::4]-5])
    if o.cover:
        v=np.load(W/'metrics'/f'{a.who}-{o.bank}-{side}-angles.npy')
        q=contour(a,side,v,defaults(a.who))
        diff=np.abs(q-v).max((1,2,3))
        indices=np.argsort(-diff)
        keep=np.r_[indices[:o.cover],indices[:30*o.cover:29],np.arange(0,len(v),max(1,len(v)//o.cover))]
        active=np.union1d(active,keep)
    return D,active.clip(0,len(D.store)-1)[::o.stride]

def trial(a,o,side,D,rows):
    ids,f=region(a,'Hand',1 if side=='Left'else -1)
    surface=Surface(a.p[ids],f)
    if o.fast:
        from gpu_crossings import FastSurface
        auditor=FastSurface(surface)
    skin=Skin(a,ids,normals=False)
    raw=a.first[ids]
    dom=a.J[raw,a.W[raw].argmax(1)].astype(int)
    name=[k.replace(side+'Hand','')or 'Palm'for k in a.joints]
    for version,cfg in options(a,o).items():
        if o.versions and version not in o.versions:continue
        elapsed=time.monotonic()
        row=[];indices=[];steps=[];moves=[]
        for i in range(0,len(rows),120):
            ii=rows[i:i+120];m=D.matrices(ii)
            if cfg is not None:
                d=inputs(a,m,side);v=contour(a,side,d,cfg)
                ix=joint_ids(a,side).ravel()
                M=articulate(a,m.copy(),side,v)
                z=a.jp[ix]+np.tile(np.array([.018 if side=='Left'else -.018,0,0]),(len(ix),1))
                dx=1000.*(position(M[:,ix],z)-position(m[:,ix],z))
                moves.append(np.linalg.norm(dx,axis=2).max(1))
                q=D.coefs(ii)
                w=coefficients(a,M,0)
                if i==0:
                    check=coefficients(a,m,0)
                    print('coefficient check',np.max(abs(check[:,:q.shape[1]]-q)),flush=True)
            else:
                M=m;w=complete_weights(a,m,D.coefs(ii),D.spec['shapes'])
            q=skin.evaluate(M,w,False)[0]
            if o.fast:h,T=auditor.record(q)
            else:
                q=to_np(q)
                h,T=record(q,surface.edges,surface.f,surface.nodes,1600)
            for j in np.flatnonzero(h):
                if not o.fast and h[j]>1600:e,t=surface.pairs(q[j])
                else:
                    l,r=T[j,:h[j]].T
                    e,t=surface.edges[l],surface.f[r]
                row.extend([int(ii[j])]*len(e))
                indices.append(np.c_[e,t])
        ix=np.concatenate(indices) if len(indices)else np.empty((0,5),int)
        r=np.array(row,dtype=int)
        groups=np.sort(dom[ix[:,[0,2]]],axis=1)
        spans=np.linalg.norm(a.p[ids[ix[:,:2]]].mean(1)-a.p[ids[ix[:,2:]]].mean(1),axis=-1)*1.e3
        far=np.unique(r[spans>34.])
        freq=Counter('-'.join(name[j]for j in pair)for pair in groups)
        print(a.who,side,version,'of',len(rows),'affected',len(np.unique(r)),'pairs',len(r),'distant',len(far),int((spans>34.).sum()),
              'mm',np.percentile(np.concatenate(moves),[50,90,100]).round(2) if moves else [],
              'sec',round(time.monotonic()-elapsed,2),freq.most_common(8),flush=True)
        path=W/'metrics'/f'{a.who}-{o.label}-{side}-{version}-fingers.npz'
        np.savez(path,rows=r,iv=raw[ix],span=spans,group=groups,names=name,selected=rows,config=cfg or [])

def options(a,o):
    return {'before':None,'loose':defaults(a.who),
            'close':[.020,.028,211.,206.,91.,17.,.23,.71,.12,1.61,.036,1.08,.29],
            'lift':[.023,.031,209.,204.,89.,16.,.18,.72,.185,1.77,.046,1.33,.39],
            'precision':[0.02,0.028,209,204,89,16,0.18,0.72,0.12,1.77,0.035,1.33,0.39],
            'bridge':[.020,.028,209.,204.,89.,16.,.18,.72,.12,1.77,.035,1.84,.39],
            'broad':[.020,.028,209.,204.,89.,16.,.18,.72,.12,1.77,.035,2.34,.39],
            'joint':[.020,.028,209.,204.,89.,16.,.18,.72,.12,2.08,.035,2.12,.39],
            'settled':[.020,.028,209.,204.,89.,16.,.18,.72,.12,1.77,.035,1.33,.39,1],
            'repeat':[.020,.028,209.,204.,89.,16.,.18,.72,.12,1.77,.035,1.52,.39,1],
            'palm':[.022,.025,212.,208.,92.,18.,.30,.75,.0,1.58,.032,1.62,.32],
            'firm':[.022,.027,205.,200.,79.,21.,.32,.80,.5,1.65],
            'subtle':[.026,.020,211.,208.,89.,18.,.39,.47,.17,1.25],
            'web':[.021,.018,208.,206.,88.,16.,.31,.61,.0,.96]}
def main():
    p=argparse.ArgumentParser()
    p.add_argument('label')
    p.add_argument('--tag',default='trial52');p.add_argument('--bank',default='set100')
    p.add_argument('--who',nargs='+',choices=PAIR,default=PAIR)
    p.add_argument('--sides',nargs='+',choices=SIDES,default=SIDES)
    p.add_argument('--versions',nargs='+')
    p.add_argument('--rows',nargs='+',type=int)
    p.add_argument('--movie',action='store_true')
    p.add_argument('--stride',type=int,default=1)
    p.add_argument('--cover',type=int,default=0)
    p.add_argument('--fast',action='store_true')
    p.add_argument('--threads',type=int,default=4)
    o=p.parse_args()
    set_num_threads(o.threads);torch.set_num_threads(3)
    for who in o.who:
        a=ready(who,o.tag)
        for side in o.sides:
            D,rows=corpus(a,o,side)
            trial(a,o,side,D,rows)
        del a
if __name__=='__main__':main()
