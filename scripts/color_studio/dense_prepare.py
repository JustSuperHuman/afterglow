"""Freeze a sequence of full-rate rig states to compare a proposed retarget pass."""
from studio import *
from cycle_eval import Reader
from swivel import swivel,read_net
from posture import chain
from shoulder_path import conditioned
from wrist_motion import apply as wrists
from motion import helper_rotations
from batched_response import coefficients
from stance import live
import time,argparse

def forward(a,m,o):
    p=a.profile
    y=swivel(a,m,read_net(a,o.swivel))
    if o.footing:
        import stride_space
        control=stride_space.read(a,o.footing)
        y=stride_space.fit(a,y,control)
    if o.trunk!='off':y=chain(a,y,dict(field=o.trunk))
    if o.footing and control.get('cross'):
        from step_arc import cross
        y=cross(a,y,control['cross'])
    if o.footing and control.get('swing'):
        from step_reach import apply
        y=apply(a,y,control['swing'])
    if getattr(o,'nape',False):
        from astraskin_dense_mslimit import apply
        y=apply(a,y)
    y=conditioned(a,y,p)
    y=wrists(a,y,p['MotionFit'][1])
    if o.arms:
        import arm_field
        y=arm_field.contact(a,y,arm_field.read(a,o.arms))
        if o.resettle:y=conditioned(a,y,p)
    return helper_rotations(a,y,p,copy=False)

def export(a,o):
    data=Reader(a,o.source)
    p=W/'test'/o.dest
    p.mkdir(parents=True,exist_ok=True)
    f=p/(a.who+'-cycles')
    spec=dict(data.spec);spec['shapes']=a.names
    assert not f.with_suffix('.bin').exists()
    t=time.monotonic()
    with f.with_suffix('.bin').open('wb')as out:
        for i in range(0,data.steps[-1],1000):
            X=data.matrices(slice(i,i+1000))
            y=forward(a,X,o);w=coefficients(a,y,6)
            z=np.c_[y.transpose(0,1,3,2).reshape(len(y),-1),w]
            assert np.isfinite(z).all()
            z.astype('<f4').tofile(out)
            if i%10000==0:print(a.who,i,round(time.monotonic()-t,2),flush=True)
    f.with_suffix('.json').write_text(json.dumps(spec))
    print('saved',a.who,f.name,len(Reader(a,o.dest).store),round(time.monotonic()-t,2),flush=True)

def sparse(a,o):
    p=W/'perform'/'battery'/o.dest
    p.mkdir(exist_ok=True,parents=True)
    d=dict(np.load(W/'perform'/'battery'/'guard52'/(a.who+'-long.npz')))
    rows=live('guard52',a.who)[2]
    raw=np.concatenate([a.load_capture(valid)[0] for valid in [True,False]])
    m=forward(a,raw,o);w=coefficients(a,m,10)
    d['mat'][rows]=m;d['w'][rows]=w
    f=p/(a.who+'-long.npz')
    assert not f.exists()
    np.savez(f,**d)
    print('saved',a.who,len(m),f,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest');p.add_argument('--tag',default='trial52')
    p.add_argument('--source',default='dense0');p.add_argument('--trunk',default='field57')
    p.add_argument('--swivel',default='swivel50')
    p.add_argument('--carry',nargs=5,type=float);p.add_argument('--corridor');p.add_argument('--girdle');p.add_argument('--settings',nargs=8,type=float)
    p.add_argument('--nape',action='store_true')
    p.add_argument('--fingers')
    p.add_argument('--footing');p.add_argument('--arms');p.add_argument('--resettle',action='store_true')
    p.add_argument('--who',nargs='+',default=PAIR);p.add_argument('--only',default='both')
    o=p.parse_args()
    for who in o.who:
        a=Model(who,o.tag,weld=False)
        if o.girdle or o.settings:
            from girdle import set_profile
            set_profile(a,o.girdle,o.settings,o.corridor,o.carry)
        if o.fingers:
            from app_profile import configure_grip
            configure_grip(a,o.fingers)
        if o.only!='dense':sparse(a,o)
        if o.only!='sparse':export(a,o)
