"""Interpolate digit quaternions, then validate the conditioned poses on the skin."""
from pad_check import *
from hands import joint_ids
from scipy.spatial.transform import Rotation

def smooth(a,m,side,sub):
    indices=joint_ids(a,side)
    R=relative(m,indices,np.asarray(a.parents)[indices])
    first=np.flatnonzero(np.arange(len(R))%24!=23)
    before=R[first];end=R[first+1]
    dr=Rotation.from_matrix((np.swapaxes(before,-1,-2)@end).reshape(-1,3,3)).as_rotvec()
    t=np.linspace(0.,1.,sub+1)
    v=before[:,None]@rotvec(dr.reshape(-1,1,5,3,3)*t[None,:,None,None,None])
    b=np.array([1,1,1] if side=='Left' else [1,-1,-1])
    return quat(v.reshape(-1,5,3,3,3))[...,1:]*b,first

def report(opt):
    torch.set_num_threads(3);set_num_threads(6)
    for who in PAIR:
        a=ready(who,opt.tag)
        M,_=a.load_capture(True)
        path=W/'work'/opt.pads/(who+'-pads.json')
        profile=json.loads(path.read_text())
        summary={}
        for side in SIDES:
            x,first=smooth(a,M,side,opt.steps)
            base=adjusted(x,np.array(a.profile['Thumb']),a.profile['Grip'][0])
            after,b0,b1=pads(base,profile[side+'Pad'],slack=opt.slack)
            moved=after-base
            K=np.linalg.norm(moved,axis=-1).max((1,2))*114.59
            ids=np.flatnonzero((b0<opt.near)&(np.arange(len(x))%(opt.steps+1)!=opt.steps))
            # Remove exact repeated held poses without throwing away transitional frames.
            _,j=np.unique(x[ids].reshape(len(ids),-1).round(5),axis=0,return_index=True)
            ids=ids[np.sort(j)]
            def deriv(q):
                return np.diff(q.reshape(len(first),-1,45),axis=1)
            delta=deriv(moved)
            mag=np.linalg.norm(delta,axis=-1)
            speed=np.maximum(.001,np.linalg.norm(deriv(base),axis=-1))
            smoothness=np.linalg.norm(np.diff(delta,axis=1),axis=-1)
            info=dict(samples=len(after),active=int((K>.001).sum()),examined=len(ids),
                shift=float(K.max()),change=float((mag/speed).max()),rise=float(smoothness.max()*114.59))
            print(who,side,info,flush=True)
            if len(ids):
                state=articulate(a,a.bind(len(ids)),side,after[ids])
                w=coefficients(a,state)
                labels=[str(first[i//(opt.steps+1)])+'+'+str(i%(opt.steps+1))for i in ids]
                result=clusters(a,side,state,w,labels,np.arange(len(ids)))
                info['contacts']={labels[i]:v['groups']for i,v in result.items()}
                info['pinch']={labels[i]:v['groups']['Index-Thumb']for i,v in result.items()if 'Index-Thumb' in v['groups']}
                print('thumb index',list(info['pinch'].items())[:12],flush=True)
                del state,w
            summary[side]=info
            (W/'metrics'/f'{who}-{opt.label}-finger-flow.json').write_text(json.dumps(summary))
        del a
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('pads');p.add_argument('label')
    p.add_argument('--steps',type=int,default=16)
    p.add_argument('--slack',type=float,default=.15)
    p.add_argument('--near',type=float,default=1.8)
    report(p.parse_args())
