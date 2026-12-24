"""Check a candidate displacement of the lifted knee while maintaining leg length."""
from femur_lab import *

def compare(a,o):
    rows=np.array(o.rows)
    foot=stride_space.read(a,o.foot)
    m=prepare(a,Reader(a,'dense0').matrices(rows),foot,o.trunk)
    base=step_arc.out(a,m,foot['cross'])
    limits=np.array(foot['cross']['limit'])
    effort=np.arctanh((base/limits).clip(-.999999,.999999))
    changes=np.array(o.raw)
    cc=np.repeat(effort[:,None],len(changes),1)
    cc[:,:,o.side,3]+=changes
    for k in range(len(changes)):
        cc[:,k,o.side,2]+=changes[k]*o.depth
    y=apply(a,np.repeat(m,len(changes),0),foot,(limits*np.tanh(cc)).reshape(-1,2,5))
    part=Folds(a)
    hits=part.count(y,50.).reshape(len(m),len(changes),-1)
    p=position(y,a.jp).reshape(len(m),len(changes),-1,3)
    delta=np.linalg.norm(p-p[:,:1],axis=-1)*1.e3
    c=a.idx[SIDES[o.side]+'Leg']
    print('raw',changes,flush=True)
    for i,r in enumerate(rows):
        print(r,'base',hits[i,0,[0,1,3]],'trials',hits[i,:,0].tolist(),'moves',delta[i,:,c].round().astype(int).tolist(),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('who',choices=PAIR);p.add_argument('--rows',type=int,nargs='+',required=True)
    p.add_argument('--foot',default='line160');p.add_argument('--trunk',default='arc171')
    p.add_argument('--side',type=int,default=1)
    p.add_argument('--depth',type=float,default=0.)
    p.add_argument('--tag',default='pilotRig169')
    p.add_argument('--raw',type=float,nargs='+',default=[0,-.105,-.21,-.315,-.42,-.57,-.72,-.9,-1.1,-1.3,-1.6])
    o=p.parse_args();set_num_threads(3);torch.set_num_threads(2)
    with threadpool_limits(1,user_api='blas'):compare(Model(o.who,o.tag),o)
