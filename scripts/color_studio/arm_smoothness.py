"""Compare arm motion relative to the upper thorax across dense timestamps."""
from studio import Model,W,SIDES,PAIR
from cycle_eval import Reader
from shoulder_path import frames,size
import numpy as np,argparse
def points(a,reader):
    blocks=[]
    for i in range(0,len(reader.store),1141):
        m=reader.matrices(slice(i,i+1141))
        values=[]
        for s in SIDES:
            f=frames(a,s,m)
            values.append(np.stack([f[k]for k in ('A','E','H')],1))
        blocks.append(np.stack(values,axis=1))
    return np.concatenate(blocks)
def compare(who,o):
    a=Model(who,'trial52',weld=False)
    reader=Reader(a,o.reference)
    base=points(a,reader)
    prev=reader.adjacent();nxt=np.argsort(prev)
    interior=np.ones(len(base),bool)
    interior[reader.steps[:-1]]=False;interior[reader.steps[1:]-1]=False
    def accel(raw):return raw[nxt]+raw[prev]-2*raw
    def speed(raw):return raw-raw[prev]
    def pct(v):
        return np.round(np.percentile(v[interior].reshape(-1,3),[95,99.5,99.95,100],axis=0).T,1).tolist()
    print(who,o.reference,'speed',pct(size(speed(base))),'accel',pct(size(accel(base))),flush=True)
    for tag in o.bank:
        bank=Reader(a,tag)
        pose=points(a,bank)
        d=pose-base
        extra=accel(d)
        print(tag,'delta',pct(size(d)),'speed',pct(size(speed(d))),'accel',pct(size(extra)),flush=True)
        print('actual',pct(size(accel(pose))),flush=True)
        for prefix,v in [('inc',size(extra)),('large',size(d))]:
            score=v.max((1,2))*interior
            windows=[]
            for row in np.argsort(-score)[:1500]:
                if any(abs(row-j[0])<31 for j in windows):continue
                side,part=np.unravel_index(v[row].argmax(),v[row].shape)
                windows.append([int(row),float(round(score[row],2)),SIDES[side][0]+'AEH'[part],reader.name(row)])
                if len(windows)>=o.peak:break
            print(prefix,windows,flush=True)
        if o.label:
            np.savez(W/'metrics'/(who+'-'+o.label+'-'+tag+'-timing.npz'),
                change=size(d).astype('f'),acc=size(extra).astype('f'),motion=size(accel(pose)).astype('f'),
                speed=size(speed(d)).astype('f'),base=size(accel(base)).astype('f'),interior=interior)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--reference',default='dense0')
    p.add_argument('--bank',nargs='+',default=['set100','set119','set123'])
    p.add_argument('--label');p.add_argument('--peak',type=int,default=6)
    p.add_argument('--who',nargs='+',default=PAIR)
    o=p.parse_args()
    for who in o.who:compare(who,o)
