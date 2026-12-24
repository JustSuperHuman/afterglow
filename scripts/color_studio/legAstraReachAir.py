"""Private reference for the two posed HipAir coefficients."""
from legAstraReachProfile import *


def unit3(v):
    return v/np.linalg.norm(v,axis=-1,keepdims=True).clip(1.e-12)


def cubic(x):
    t=np.clip(x,0.,1.)
    return t*t*(3.-2.*t)


def air(a,m):
    def joint(name):
        j=a.idx[name]
        return position(m[:,j],a.jp[j])
    dot=lambda x,y:np.sum(x*y,axis=-1)
    U=unit3(joint('Spine2')-joint('Hips'))
    H=m[:,a.idx['Hips'],:3,:3]
    values=[]
    for side,other,sign in [('Left','Right',1.),('Right','Left',-1.)]:
        hip=joint(side+'UpLeg')
        knee=joint(side+'Leg')
        ankle=joint(side+'Foot')
        d=unit3(knee-hip)
        h=unit3(ankle-knee)
        lift=ankle[:,1]-joint(other+'Foot')[:,1]
        close=.36+dot(d,U)+.4*sign*dot(U,H[:,:,0])-dot(U,H[:,:,1])
        values.append(cubic((lift-.285)/.185)*cubic((.18-dot(d,h))/.51)*cubic(close/.21))
    return np.stack(values,axis=1)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--banks',nargs='+',default=['set163','set165'])
    p.add_argument('--base',default='raised152')
    p.add_argument('--write',action='store_true')
    opt=p.parse_args()
    sample=[2850,18900,60752,60990,61024,61050,61052,61054,61141,61169,61710,62521,62522,62523,62549,62910]
    for who in TAG:
        a=Model(who,opt.base,weld=False)
        out=path('Air',who)
        m,w,names=take_data(a,'staged34')
        table=air(a,m)
        print(who,'staged34',len(table),'peak',float(table.max()),flush=True)
        assert not table.any()
        for name in opt.banks:
            data=Reader(a,name)
            t=np.concatenate([air(a,data.matrices(slice(j,j+1400)))for j in range(0,len(data.store),1400)])
            print(who,name,t.shape,'active',(t>0.).sum(0),'max',t.max(0),'step',abs(t-t[data.adjacent()]).max(0),flush=True)
            if name=='set163':
                assert t.shape==(66106,2)
                for j,side in enumerate(SIDES):
                    with np.load(path('FanTrace',who)/f'legAstraReachFields{side}.npz')as source:
                        print(side,'outside original turn',np.flatnonzero((t[:,j]>0.)&(source['ph']==0.))[:12],flush=True)
                expected=t
                print(np.column_stack([sample,t[sample]]).round(8),flush=True)
                if opt.write:
                    final=W/'work'/'legAstraHipAir'
                    final.mkdir(exist_ok=True,parents=True)
                    file=final/(who+'.npy')
                    assert not file.exists()
                    np.save(file,t.astype('<f4'))
            elif 'expected'in locals():
                print('max departure from set163',float(np.max(abs(t-expected))),flush=True)
            np.save(out/('legAstraReach'+name+'.npy'),t.astype('<f4'))
        del data,a
        gc.collect()
