"""Compare pronation and flexion limits on one digit, with the neighbours present."""
from knuckles import *
from hands import inputs,articulate
from batched_response import coefficients

def probe(a,m,w,l,side,rows,full=False):
    p=select(a,'Pinky',side)
    # Include the full interdigit web on the ulnar side.
    x,y,z=a.p.T
    k=side+'HandPinky'
    angle=1. if side=='Left'else -1.
    extend=(x*angle>a.head(k+'1')[0]*angle-.018)&(z<a.head(k+'2')[2]+.023)
    trim(a,p,extend,rings=2)
    surf=Surface(p.p,p.faces)
    q=a.canonical(m[rows],side+'Hand').astype(float)
    v=inputs(a,q,side)
    def test(title,v):
        u=articulate(a,q.copy(),side,v)
        co=coefficients(a,u)
        Q=current(a,p,u,co)
        r,iv=scan(Q,surf,np.arange(len(u)))
        loss=np.bincount(r,minlength=len(u))
        print(title,'poses',np.count_nonzero(loss),'hits',len(r),'peak',loss.max(),flush=True)
        return Q,r,iv
    y=v[:,3,1,2]
    print(a.who,side,'PIP',np.degrees(2*np.arcsin(np.percentile(y,[0,25,50,75,100]))).round(1),p.n)
    q0,r,iv=test('original',v)
    for i in [106,102,98,94,90]:
        x=v.copy();x[:,3,1,2]=np.maximum(y,-np.sin(np.radians(.5*i)))
        test('angle'+str(i),x)
    for i in [-.04,-.023,.016,.034,.055]:
        x=v.copy();x[:,3,0,1]+=i
        test('splay'+str(i),x)
    for i in [-.055,-.025,.024,.052]:
        x=v.copy();x[:,3,0,0]+=i
        test('axial'+str(i),x)
    if len(r):
        core=p.ix[iv]
        choose=r==r[np.argmax(np.ptp(p.p[iv][:,:,0],axis=1))]
        row=rows[r[choose][0]]
        ix=np.unique(core[choose])
        print('worst',row,l[row],len(ix),'vertices',np.percentile(1000*a.p[ix],[0,50,100],axis=0).round(2))
        np.savez(W/'metrics'/f'{a.who}-{side}-pinky.npz',pairs=a.first[core],rows=rows[r],point=1000*a.p[core].astype('f'))

def run(opt):
    torch.set_num_threads(3);set_num_threads(5)
    for who in opt.who:
        a=ready(who,opt.tag)
        m,w,l=bank(a,'palm2')
        for side in opt.sides:
            report=json.loads((W/'metrics'/f'{who}-arcadia1-{side}-palms.json').read_text())
            rows=np.array([int(k)for k,v in report.items() if any('Pinky' in h for h in v['groups'])],int)
            probe(a,m,w,l,side,rows)
        del a
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('--who',nargs='+',default=PAIR)
    ap.add_argument('--sides',nargs='+',default=SIDES)
    run(ap.parse_args())

