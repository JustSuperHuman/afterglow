"""Pressure spans on the closed knee and the separate Achilles / hip interface."""
from legAstraReachTerminal import *
from motion import synthetic
from studio import orient


def deep_raw(a,side):
    cases=np.array([[ang,po,lo,hi,0.]for ang in (155.,156.,157.,157.5,158.)
        for po in (-27.,0.,27.)for lo in (-35.,0.,35.)for hi in (-25.,0.,25.)])
    loops=stress_bends(a,cases)
    varying=np.array([[x,y,z]for x in (-10.,0.,10.,25.,55.,90.,120.)
        for y in (-10.,0.,30.)for z in (156.,157.,158.)])
    orientX=lambda ang:orient(np.array([1.,0.,0.]),np.deg2rad(ang))
    sweep=synthetic(a,{side+'UpLeg':orientX(-varying[:,0]),side+'Leg':orientX(varying[:,2]),side+'Foot':orientX(varying[:,1])})
    poses=helper_rotations(a,np.concatenate([loops,sweep]),a.profile)
    c=np.stack([a.weights(x)for x in poses])
    return cases,varying,poses,c


def survey(a,r,p,opt):
    ca,sa,m,c=deep_raw(a,p.leg)
    add=np.array([61050],int)
    source,co=motion(a,r,add)
    m=np.concatenate([m,source]);c=np.concatenate([c,co])
    data=[];curves=[];base=[]
    print(a.who,p.leg,'sets',len(ca),len(sa),flush=True)
    for start in range(0,len(m),18):
        sl=slice(start,start+18)
        state=posed(a,p,m[sl],c[sl])
        H,rows,iv=all_hits(p,state.q)
        for j,(q,F,B)in enumerate(zip(state.q,state.F,state.root)):
            i=j+start
            pr=depth(p,q-B,F,gap=1.,box=(-132.,32.,132.,532.))
            iv0=iv[rows==j]
            y=p.y[iv0]
            b0=(y.min(1)<0)&(y.max(1)>0)
            b1=b0&(y.min(1)<-230.)&(y.max(1)>200.)
            item=[H[j],np.sum(b0&~b1),np.sum(b1)]
            restrict=np.where((pr.Y>=226),pr.gap,1.e3)
            limits=[np.min(pr.gap[:,:192])]
            for bin0 in (256,296,336,376,416,456):
                limits.append(np.min(restrict[:,bin0-32:bin0+8]))
            item.extend(limits)
            ii=np.unravel_index(restrict.argmin(),restrict.shape)
            item.extend([restrict.min(),pr.X[ii[0],0],pr.Y[0,ii[1]],np.sum(np.maximum(0.,-restrict))*.001])
            data.append(item)
            curves.append(pr.gap.min(0))
            if i==len(m)-1 or i==13+4*27:
                b=np.arange(62,512,12)-32
                g=pr.gap[:,b]
                top=g.argmin(0)
                print('  neutral'if i<len(ca)else'  61050',
                    'crossings (local/ankle)',item[1:3],'profile [h,x,gap] mm',
                    np.c_[b+32,pr.X[top,0],g.min(0)].round(1).tolist(),flush=True)
                cidx=np.unique(iv0[b1])
                for upper in [True,False]:
                    ix=cidx[(p.y[cidx]>0)==upper]
                    if len(ix):
                        x=p.bind[ix]
                        print('    groups',upper,'world bind',np.stack([x.min(0),x.mean(0),x.max(0)]).round(1).tolist(),flush=True)
                base.append((iv0,q,F,B))
    stats=np.array(data)
    print('real angular',np.round(Rotation.from_matrix(np.array([relative(m[-1],a.idx[p.leg+z],a.parents[a.idx[p.leg+z]]) for z in ['UpLeg','Leg','Foot']])).as_rotvec(degrees=True),2),flush=True)
    d=stats[:len(ca)]
    for ang in np.unique(ca[:,0]):
        t=d[ca[:,0]==ang]
        print('  angle',ang,'contact frames, edges and local via complete limb',np.count_nonzero(t[:,:3],0),t[:,:3].sum(0).astype(int),
           'min gap',t[:,10].round(1).min(),'max ml',t[:,13].round(1).max(),flush=True)
    print('axial 158 depths by upper roll/pole', d[:,10].reshape(5,3,3,3)[-1].round(1).tolist(),flush=True)
    print('sweep 158 depths by hip/plantarflex',stats[len(ca):-1,10].reshape(-1,3,3)[:,:,2].round(1).tolist(),flush=True)
    print('all bins',np.min(d,axis=0).round(1),flush=True)
    out=path(opt.out,a.who)
    np.savez_compressed(out/f'legAstraReachSurvey{p.leg}.npz',axial=ca,hip=sa,stats=stats,profiles=np.array(curves))


if __name__=='__main__':
    t=arguments()
    t.add_argument('--side',nargs='+',default=['Right','Left'])
    t.set_defaults(out='TerminalSurvey',bank='set167')
    opt=t.parse_args()
    for who in opt.who:
        a=ready(who,opt.base)
        r=Reader(a,opt.bank)
        for side in opt.side:survey(a,r,legmask(a,side),opt)
        del a,r
        gc.collect()
