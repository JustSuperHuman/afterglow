"""Review the exposed highlight and any remaining reverse faces from the full scan."""
from astraleg_densenormview import *
import astraleg_densevisibility as ray
from types import SimpleNamespace as NS


def proof(a,r,tag,out,already=False):
    owner=a.who
    side='Left'
    report=json.loads((folder(out,owner)/'legAstraDenseNormalGuard.json').read_text())[0]
    track=np.load(folder(out,owner)/'legAstraDenseNormalGuard.npz')['set100'][0]
    remaining=np.flatnonzero(track[:,4]>0.)
    if not already:
        for p in folder('Final',owner).glob('*.npz'):apply_patch(a,p)
    ids,lut,f=setup(a,side)
    material=Live(a,ids,True)
    p=source(tag,owner)
    apply_patch(a,p)
    after=Live(a,ids,True)
    if len(remaining):
        opt=NS(tag='Final',only=remaining.tolist(),more=None,original=True,out=out,
               rows=[int(remaining[0]),int(remaining[1]),int(remaining[-1])],
               scan=out,px=264,aa=2,close=39.)
        ray.run(a,r,table(owner),side,opt)
        pages(a,r,side,opt)
        data=np.load(folder(out,owner)/'legAstraDenseLeftVisibility.npz')
        touched=np.isin(data['ids'][data['iv']],np.load(p)['ix']).any(1)
        marked=touched&data['reverse']
        print('remaining on modified faces',int(marked.sum()),'peak visible mm²',
              round(float(data['visibility'][marked].max()),6),'peak area mm²',round(float(data['amount'][marked].max()),5),flush=True)
    data=np.load(folder('Visible',owner)/'legAstraDenseLeftVisibility.npz')
    active=data['reverse']&(data['rows']==15101)
    axis=data['dirs'][data['visibility'][active].sum(0).argmax()]
    pivot=np.unique(data['iv'][active])
    rows=[15101,15107,report['ordinary']['peakRow'],-1-report['stage']['peakRow']]
    size=304
    m,w=motion(a,r,np.maximum(0,rows))
    M,U,L=take_data(a,'staged34')
    m[-1],w[-1]=M[-1-rows[-1]],U[-1-rows[-1]]
    xx,n0=local(a,m,*material.pose(m,w),side)
    yy,n1=local(a,m,*after.pose(m,w),side)
    assert np.array_equal(xx,yy)
    color=np.zeros(len(f),'f')
    cap=np.full((39,4*size,3),(31,25,20),'B')
    for j,label in enumerate(['Final','With normal correction','Final close-up','Corrected close-up']):
        caption(cap,label,(j*size+10,26),.53)
    parts=[cap]
    for i,row in enumerate(rows):
        x=xx[i]
        mid=x[pivot].mean(0)
        n=vertex_normals(x,f)
        view=axis if row==15101 else norm(n[pivot].mean(0))
        up=np.array([0.,1.,0.])if abs(view[1])<.75 else np.array([0.,0.,1.])
        ctx=.25*mid+.75*x[abs(x[:,2]-mid[2])<88.].mean(0)
        labels=[str(row)+'    '+r.name(row)if row>=0 else L[-1-row]]
        head=np.full((35,size*4,3),(23,19,16),'B')
        caption(head,labels[0],(11,24),.5)
        images=[render(x,z,f,color,c,view,up,scale,size,aa=2)for c,scale in [(ctx,184.),(mid,54.)]for z in (n0[i],n1[i])]
        parts+=[head,np.hstack(images)]
    assert cv2.imwrite(str(folder(out,owner)/'legAstraDenseMatched.png'),np.vstack(parts))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='Optional/ForefootNormals')
    p.add_argument('--out',default='OptionalProof')
    opt=p.parse_args()
    a,r=asset('mr-color')
    proof(a,r,opt.tag,opt.out)
