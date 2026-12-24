"""Verify the compact map on the full source clock and write portable regression cases."""
from legAstraReachProfile import *
from legAstraReachRule import sample,apply,compact
from legAstraReachCheck import change,transform

CONTROLS=[2850,2912,18900,24823,24894,25416,62113,65476]
CHECKS=[29489,29561,39404,60752,60990,61020,61024,61052,61054,61141,61169,61710,61802,62522,62549,62910]


def point(a,m,name):
    return position(m[:,a.idx[name]],a.head(name))


def references(a,r,table,rule,tag,folder):
    who=a.who
    selected=np.array(sorted(CHECKS+CONTROLS))
    m=r.matrices(selected)
    after=apply(a,m,table)
    probes=[]
    for side in SIDES:
        angles=[]
        for j in range(0,len(r.store),700):
            mat=r.matrices(slice(j,j+700))
            angles.extend(sample(a,mat,side,table)[2])
        angles=np.array(angles)
        rows=np.flatnonzero(angles>1.e-6)
        assert all(angles[CONTROLS]==0.),(side,angles[CONTROLS])
        src=path(tag,who)/f'legAstraReach{side}Check.npz'
        if src.exists():
            z=np.load(src)
            print(who,side,'activation discrepancy',np.setxor1d(rows,z['rows']),flush=True)
            assert np.array_equal(rows,z['rows'])
            assert np.max(abs(angles[rows]-z['angle']))<1.e-8
        m0,w0=motion(a,r,rows)
        full=apply(a,m0,table)
        y,u,theta=transform(rule)(a,m0,w0,side)
        # Helper transforms are regenerated later. Compare every driving limb joint now.
        jj=[a.idx[side+k]for k in ('UpLeg','Leg','Foot','ToeBase')]
        error=np.max(abs(y[:,jj]-full[:,jj]))
        assert error<1.e-8
        assert np.max(abs(theta-angles[rows]))<1.e-8
        print(who,side,'active',len(rows),'above1',int((angles>1.).sum()),'peak',round(float(angles.max()),5),
              'matrix error',float(error),'max at posture cases',float(angles[CONTROLS].max()),flush=True)
        _,axis,phi=sample(a,m,side,table)
        other='Right'if side=='Left'else 'Left'
        H=m[:,a.idx['Hips'],:3,:3]
        for i,k in enumerate(selected):
            if k not in CONTROLS and phi[i]<.000001 and side=='Left':continue
            pts={name:point(a,m,name)[i].round(9).tolist()for name in [
                 'Hips','Spine2','LeftUpLeg','RightUpLeg',side+'Leg',side+'Foot',side+'ToeBase',other+'Foot',other+'ToeBase']}
            pts.update(HipsX=H[i,:,0].round(9).tolist(),HipsY=H[i,:,1].round(9).tolist(),
                       SpineY=m[i,a.idx['Spine'],:3,1].round(9).tolist())
            out={x:point(a,after,side+x)[i].round(9).tolist()for x in ('Leg','Foot','ToeBase')}
            probes.append(dict(side=side,row=int(k),label=r.name(int(k)),points=pts,
                 degrees=round(float(phi[i]),7),axis=axis[i].round(9).tolist(),expected=out))
    (folder/'legAstraReachExamples.json').write_text(json.dumps(probes,indent=2))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='Verify18')
    p.add_argument('--out',default='Delivery')
    opt=p.parse_args()
    rule=json.loads((path(opt.tag)/'legAstraReachRule.json').read_text())
    sheets={who:compact(rule,who)for who in TAG}
    for who,table in sheets.items():
        a=Model(who,SOURCE,weld=False)
        r=Reader(a,BANK)
        out=path(opt.out,who)
        references(a,r,table,rule,opt.tag,out)
        del a,r
        gc.collect()
    (path(opt.out)/'legAstraReachTables.json').write_text(json.dumps(sheets,indent=2))


if __name__=='__main__':main()
