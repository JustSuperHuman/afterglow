"""Score candidate upper-arm rotation on the active library poses."""
from axial_bend import *
from forearm_alignment import values,apply
from arm_assess import restore
from batched_response import coefficients
import scipy.spatial.transform

def assessment(o,a):
    path=W/'work'/'roll177'/(a.who+'-set163.npy')
    if o.bank=='set163' and path.exists():angle,pole,roll,twist,_=np.load(path).transpose(2,0,1)
    else:
        bank=Reader(a,o.bank)
        lst=[]
        for i in range(0,len(bank.store),1800):
            m=bank.matrices(slice(i,i+1800))
            lst.append(np.stack([np.rad2deg(info(a,m,s))*[1.,sgn,sgn,sgn]for s,sgn in zip(SIDES,[1.,-1.])],1))
        angle,pole,twist,roll=np.concatenate(lst).transpose(2,0,1)
    amount=o.limits[PAIR.index(a.who)*2:][:2]
    spin,flex=values(angle,pole,twist,roll,amount)
    bank=Reader(a,o.bank)
    prev=bank.adjacent();nxt=np.argsort(prev)
    ids=np.flatnonzero(np.max(abs(spin),axis=1)>o.min)
    print(a.who,'roll and unbend degrees',amount,'affected',len(ids),'speed',abs(spin-spin[prev]).max().round(1),'acc',abs(spin[nxt]+spin[prev]-2.*spin).max().round(1),flush=True)
    sides=[];main=bank.matrices(ids)
    after=restore(a,main,apply(a,main,amount),False)
    for j,s in enumerate(SIDES):
        g=Zone(a,s)
        pick=np.flatnonzero(abs(spin[ids,j])>o.min)
        v=g.count(after[pick],True)
        selected=ids[pick]
        before=g.count(main[pick],True)
        print(s,'tested',len(pick),'cuts',np.sum(before[:,:4],0),'=>',np.sum(v[:,:4],0),'max shoulder',round(v[:,6].max(),2),'max elbow',round(v[:,8].max(),2),flush=True)
        print('remaining (frame delta roll flex previous current, elbow, shoulder)',np.column_stack((selected,spin[selected,j],flex[selected,j],before[:,0],v[:,0:2],v[:,3]))[v[:,0]>0].round(2).tolist()[:27],flush=True)
        wrist=a.idx[s+'Hand'];I=a.idx[s+'ForeArm']
        e=np.linalg.norm(position(main[:,I],a.jp[I])-position(after[:,I],a.jp[I]),axis=-1)
        assert e.max()<3e-7
        p=np.zeros((len(angle),3));p[ids]=(position(after[:,wrist],a.jp[wrist])-position(main[:,wrist],a.jp[wrist]))*1000
        n=lambda z:np.linalg.norm(z,axis=1).max().round(2)
        print('hand path max, speed, acc (mm)',n(p),n(p-p[prev]),n(p[prev]+p[nxt]-2*p),flush=True)
        np.savez(W/'metrics'/(a.who+'-'+o.id+s+'.npz'),rows=selected,pose=spin,flex=flex,hits=v,before=before,wrist=p)
        del g
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('id');p.add_argument('--bank',default='set163');p.add_argument('--tag',default='figure177')
    p.add_argument('--min',type=float,default=.20)
    p.add_argument('--limits',nargs=4,type=float,default=[32.,7.35,32.,4.32])
    p.add_argument('--who',choices=PAIR,nargs='+',default=PAIR)
    o=p.parse_args()
    torch.set_num_threads(2);set_num_threads(3)
    with threadpool_limits(1,user_api='blas'):
        for who in o.who:assessment(o,ready(who,o.tag))
