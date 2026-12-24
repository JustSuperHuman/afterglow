"""Bind to the exact current motion bank and compare joint-local inputs."""
from astraskin_digit_long import *

def location(p,tag):return OUT/f'{p.name}-{tag}-inputs.npz'
def source(a,tag):
    clock=Reader(a,tag)
    n=len(clock.store)
    assert n==66106
    for side in SIDES:
        p=read(a.who,side)
        assert p.dense==n
        shape=[a.names.index(k)for k in p.active]
        joint=a.idx[p.side+'Hand']
        assert np.all(np.array(a.joints)[p.joints]==p.joint_names)
        finger=np.array([name.startswith(p.side+'Hand')for name in p.joint_names])
        digit=np.array(['Digits' in key for key in p.names])
        ws=[];ms=[];pmax=[];turn=[];dx=[]
        t0=time.monotonic()
        for start in range(0,n,960):
            seq=slice(start,min(n,start+960))
            m=clock.matrices(seq)
            w=complete_weights(a,m,clock.coefs(seq),clock.spec['shapes'])
            ws.append(w[:,shape].astype('f'))
            mm=m[:,p.joints]
            local=np.linalg.inv(m[:,joint,None])@mm
            ms.append(mm.astype('f'))
            d=local-p.mat[seq]
            pos=(d[...,:3,:3]@a.jp[p.joints,:,None])[...,0]+d[...,:3,3]
            pmax.append(length(pos[:,finger]).max(1)*1000.)
            turn.append(abs(d[:,finger,:3,:3]).max((1,2,3)))
            dx.append(abs(d).max((1,2,3)))
        ws=np.concatenate(ws)
        ms=np.concatenate(ms)
        delta=abs(ws[:,p.cols]-p.F[:n])
        dp=delta[:,digit].max(1); dw=delta[:,~digit].max(1)
        check=np.unique(np.r_[p.risk,np.argmax(dp),np.argmax(dw),np.linspace(0,n-1,83,dtype=int)])
        raw=coefficients(a,clock.matrices(check),1)[:,shape]
        err=abs(raw-ws[check]).max()
        brief=dict(actor=p.actor,side=p.side,bank=tag,frames=n,maxFingerKey=dp.max(),
                   rowsFingerChange=int((dp>1.e-5).sum()),maxWristKey=dw.max(),rowsWristChange=int((dw>1.e-5).sum()),
                   jointBaseMm=max(np.concatenate(pmax)),localRotationElement=max(np.concatenate(turn)),
                   activeShapeError=err,shapeTests=len(check))
        report(f'{p.name}-{tag}-compare',brief)
        print(p.name,tag,'digits',round(float(dp.max()),7),int((dp>1.e-5).sum()),
              'wrist',round(float(dw.max()),7),int((dw>1.e-5).sum()),'local mm',round(float(brief['jointBaseMm']),6),
              'raw',round(float(err),7),'sec',round(time.monotonic()-t0,1),flush=True)
        np.savez(location(p,tag),weights=ws,mat=ms,rotation=np.concatenate(turn),reposition=np.concatenate(pmax),
                 changed=np.concatenate(dx))
        del p
        gc.collect()
def rebind(p,tag,canonical=False):
    if tag=='bank':return p
    q=SimpleNamespace(**vars(p))
    q.name=p.name+'-'+tag
    with np.load(location(p,tag))as f:
        mat=f['mat']
        if canonical:
            j=list(p.joint_names).index(p.side+'Hand')
            mat=np.linalg.inv(mat[:,j,None].astype(float))@mat
        q.mat=np.concatenate([mat.astype('f'),p.mat[p.dense:]])
        q.weights=np.concatenate([f['weights'],p.weights[p.dense:]])
    q.F=q.weights[:,q.cols].astype(float)
    return q
if __name__=='__main__':
    parser=select_arguments()
    parser.add_argument('tag',nargs='+')
    args=parser.parse_args()
    for actor in args.who:
        a=ready(actor,'high152')
        for tag in args.tag:source(a,tag)
        del a
        gc.collect()
