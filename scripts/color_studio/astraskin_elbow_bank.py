"""CPU elbow audit source. Keep the original unbaked high152 vertex ordering."""
from astraskin_digit_verify import *
from motion import helper_rotations,hinges
from rig import control_names
from section import project
from studio import Skin
from fit import apply_patch
import hashlib
OUT=W/'skinAstraElbowQA'
OUT.mkdir(exist_ok=True)
BASE={'mr-color':'curve177','ms-color':'curve168'}

def report(name,data):
    (OUT/(name+'.json')).write_text(json.dumps(data,indent=2,default=lambda v:v.tolist()))
def path(actor,side,tag='set163'):
    suffix='-curve177'if actor==PAIR[0]else ''
    return OUT/f'{actor}-{side}-{tag}{suffix}.npz'
def raw_engine(actor):
    a=ready(actor,'high152')
    source=BASE[actor]
    a.merged=[]
    for side in SIDES:
        file=W/'work'/source/actor/f'{source}-{side}ArmForm.npz'
        apply_patch(a,file)
        a.merged.append(hashlib.sha256(file.read_bytes()).hexdigest())
    return a

def library(a,tag='set163'):
    clock=Reader(a,tag)
    labels,m,w=motions(a,['staged34'])
    extra,x,v=motions(a,['fashion148'])
    angles=np.r_[np.arange(159),np.arange(145.25,158.,.25)]
    angles=angles[np.r_[np.ones(159,bool),np.mod(angles[159:],1.)!=0.]]
    H=helper_rotations(a,hinges(a,angles),a.profile)
    C=coefficients(a,H,1)
    groups=labels+extra+[f'test/hinge/{angle:g}'for angle in angles]
    return SimpleNamespace(clock=clock,labels=groups,h=len(labels)+len(extra),staged=len(labels),
              m=np.concatenate([m,x,H]),w=np.concatenate([w,v,C]),angles=angles)
def build(a,lib,side,tag):
    who=a.who
    p=region(a,'Elbow',side)
    arm=a.idx[side+'Arm'];mid=a.idx[side+'ForeArm']
    center=a.jp[mid]*1000.
    sign=1 if side=='Left'else -1
    dist=(p.p[:,0]-center[0])*sign
    z=(abs(dist)<183.)&(p.mask>.05)
    ids=p.ix[z];raw=a.first[ids]
    lut=np.full(len(a.p),-1,np.int32);lut[ids]=np.arange(len(ids))
    f=lut[a.f]
    f=f[(f>=0).all(1)]
    b=a.p[ids]*1000.
    allowed=control_names(a,'Elbow',side)
    # Keep all active skin fields for evaluation but solve only on approved keys.
    allnames=list(dict.fromkeys(list(allowed)+list(p.names)))
    names=[a.names.index(x)for x in allnames]
    active=np.zeros(len(a.names),bool)
    data=[a.morphs(kind)[:,ids].astype('f')for kind in ['POSITION','NORMAL']]
    for field in data:active|=np.any(field!=0.,axis=(1,2))
    active[names]=True
    allcols=np.flatnonzero(active);cols=np.searchsorted(allcols,names)
    keyvals=a.J[raw].astype(int);w=a.W[raw].astype('f')
    keyvals[w==0.]=arm
    joints,j=np.unique(keyvals,return_inverse=True)
    j=j.reshape(w.shape)
    clock=lib.clock
    n=len(clock.store);labels=np.array([clock.name(i)for i in range(n)])
    slices=[];weight=[];origins=[];frames=[];angle=[]
    def add(m,w0):
        M=np.linalg.inv(m[:,arm,None])@m
        slices.append(M[:,joints].astype('f'))
        weight.append(w0[:,allcols].astype('f'))
        pt,T,deg=project(a,p,M)
        origins.append(pt.astype('f'));frames.append(T.astype('f'));angle.append(deg)
    for k in range(0,n,1070):
        sl=slice(k,k+1070)
        m=clock.matrices(sl)
        add(m,complete_weights(a,m,clock.coefs(sl),clock.spec['shapes']))
    add(lib.m,lib.w)
    theta=np.concatenate(angle)
    src=np.load(W/'metrics'/f'{who}-raised152-set163-all163.npz')
    hits=src['parts'][src['pair']]
    key=np.isin(hits,[side[0]+x for x in ['elbow','upper','forearm']]).all(1)
    expected=src['iv'][key]
    row=src['rows'][key]
    index=np.full(len(a.P),-1,np.int32);index[raw]=np.arange(len(raw))
    source=index[expected]
    assert np.all(source>=0),np.count_nonzero(source<0)
    film=theta[n:n+lib.staged]
    print(who,side,'v',len(ids),len(f),'j',len(joints),'keys',len(allowed),len(names),len(allcols),
          'piv',center.round(2),'max deg',theta[:n].max().round(2),film.max().round(2),
          'counts',[(k,int((theta[:n]>k).sum()))for k in (110,125,135,140,150)],flush=True)
    if len(row):print('contact',len(row),len(np.unique(row)),'angles',np.percentile(theta[row],[0,25,50,75,100]).round(2),
                       'rest',np.round(((b[np.unique(source)]-center)*[sign,1.,1.]).min(0),1),
                       np.round(((b[np.unique(source)]-center)*[sign,1.,1.]).max(0),1),flush=True)
    if side=='Left':print(allnames,flush=True)
    np.savez(path(who,side,tag),actor=who,side=side,ids=ids,raw=raw,b=b.astype(float),f=f,normal=a.N[raw].astype('f'),
             j=j.astype(np.int32),w=w,d=a.D[raw].astype('f'),joints=joints,joint_names=np.asarray(a.joints)[joints],
             pivot=center,sign=sign,mask=p.mask[z],names=allnames,cols=cols,allowed=len(allowed),active=np.asarray(a.names)[allcols],
             field=data[0][allcols],shade=data[1][allcols],mat=np.concatenate(slices),weights=np.concatenate(weight),
             pt=np.concatenate(origins),T=np.concatenate(frames),theta=theta,bankLabels=labels,labels=lib.labels,
             dense=n,staged=lib.staged,hinge=n+lib.h,angles=lib.angles,iv=source,rows=row,span=src['span'][key],source=a.merged)

def read(actor,side,tag='set163',keys='pure'):
    with np.load(path(actor,side,tag))as data:p=SimpleNamespace(**dict(data))
    for key in ['actor','side']:setattr(p,key,str(getattr(p,key)))
    for key in ['sign','dense','staged','hinge','allowed']:setattr(p,key,int(getattr(p,key)))
    p.allnames=p.names
    p.allcols=p.cols
    if keys=='pure':select=np.arange(p.allowed)
    elif keys=='wrist':select=np.flatnonzero(['Wrist'in t or 'Elbow'in t for t in p.names])
    elif keys=='arm':select=np.flatnonzero(['Shoulder'in t or 'Elbow'in t for t in p.names])
    else:select=np.arange(len(p.names))
    p.names=p.names[select];p.cols=p.cols[select]
    p.F=p.weights[:,p.cols].astype(float)
    p.name=p.actor+'-'+p.side+('-curve177' if actor==PAIR[0]else '')
    p.n=len(p.b)
    p.focus=np.unique(p.iv)
    p.risk=np.unique(p.rows)
    p.offset=(p.b-p.pivot)*[p.sign,1.,1.]
    p.film=np.arange(p.dense,p.hinge)
    p.axis=np.arange(p.hinge,len(p.F))
    p.rawkeys=keys
    return p
if __name__=='__main__':
    parser=select_arguments()
    parser.add_argument('--bank',default='set163')
    args=parser.parse_args()
    for actor in args.who:
        a=raw_engine(actor)
        lib=library(a,args.bank)
        for side in args.sides:build(a,lib,side,args.bank)
        del a,lib
        gc.collect()
