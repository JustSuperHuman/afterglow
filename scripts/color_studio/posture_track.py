"""Check trunk motion at the capture's source clock, including the seams."""
from posture import *
from swivel import *
from cycle_eval import Reader
import json,argparse
def track(who,o,specs):
    a=Model(who,'trial52',weld=False);net=read_net(a,'swivel50')
    data=Reader(a,o.source)
    ixs=[a.idx[name]for name in ['Hips','Spine2','Head','LeftHand','RightHand','LeftFoot','RightFoot']]
    print(who,data.steps[-1],flush=True)
    rows=[]
    for i in range(0,data.steps[-1],1200):
        M=data.matrices(slice(i,i+1200))
        T=swivel(a,M,net)
        r=[]
        for opts in specs:
            angles=balance(a,T,**opts)if opts else np.zeros((4,len(M)))
            y=chain(a,T,angles)
            pos=position(y[:,ixs],a.jp[ixs])*1000.
            r.append(np.column_stack([np.stack(angles[:4],1),pos.reshape(len(y),-1)]))
        rows.append(np.stack(r,1))
    z=np.concatenate(rows,0);prev=data.adjacent()
    for k in range(1,len(specs)):
        t=z[:,k,:4];v=t-t[prev];L=z[:,k,4:].reshape(len(z),-1,3);raw=z[:,0,4:].reshape(len(z),-1,3)
        d=L-raw;d1=d-d[prev];d2=d1-d1[prev]
        metric=lambda x:np.percentile(x,[99,99.9,100]).round(1)
        print(k,'changed',int((np.max(abs(t),1)>.1).sum()),'max angle',np.abs(t).max(0).round(1),'step',np.abs(v).max(0).round(1),'accel',np.abs(v-v[prev]).max(0).round(1),flush=True)
        for name,sl in [('head',slice(2,3)),('hands',slice(3,5)),('feet',slice(5,7))]:
            get=lambda x:size(x[:,sl]).max(1)
            j=np.argmax(get(d1))
            print(name,'mm',metric(get(d)),'step',metric(get(d1)),'acc',metric(get(d2)),'top step',j,data.name(j),'input and output velocities',round(get(raw-raw[prev])[j],1),round(get(L-L[prev])[j],1),flush=True)
    np.savez(W/'metrics'/f'{who}-{o.test}-track.npz',y=z.astype('f'))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('test');p.add_argument('--source',default='dense35')
    p.add_argument('--who',nargs='+',default=PAIR)
    o=p.parse_args()
    specs=json.loads((W/'test'/f'{o.test}.json').read_text())
    assert specs[0] is None
    for who in o.who:track(who,o,specs)
