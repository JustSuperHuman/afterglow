"""Investigate driver limits for oblique ankle and knee rotation."""
from astraleg_densefield import *
from scipy.optimize import linprog
from setlist import programs
import warnings


def columns(who,names):
    src=W/'test'/'set100'/(who+'-cycles')
    spec=json.loads(src.with_suffix('.json').read_text())
    keys=spec['shapes']
    n=len(spec['joints'])*16
    D=np.memmap(src.with_suffix('.bin'),'<f4','r').reshape(-1,n+len(keys))[:,[n+keys.index(x)for x in names]]
    moves={p.slug for p in programs[who]}|{'switch','release'}
    G=[]
    for slug in moves:
        q=np.load(W/'perform'/'staged34'/who/(slug+'.npz'))
        cols=list(q['shapes'])
        G.append(q['w'][:,[cols.index(s)for s in names]])
    return D.astype(float),np.concatenate(G).astype(float)


def minimax(D,G,row,bound,active=None,opt_dense=True,maxcoeff=12.):
    if active is None:active=np.arange(D.shape[1])
    B=G[:,active]
    A=D[:,active]
    target=A[row]
    d=len(active)
    chosen=np.arange(0,len(A),90)
    for k in range(30):
        if opt_dense:
            S=np.vstack((A[chosen],-A[chosen]))
            R=np.vstack((B,-B))
        else:
            R=np.vstack((A[chosen],-A[chosen]))
            S=np.vstack((B,-B))
        H=np.vstack((np.c_[S,-np.ones(len(S))],np.c_[R,np.zeros(len(R))]))
        v=np.r_[np.zeros(len(S)),np.full(len(R),bound)]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result=linprog(np.r_[np.zeros(d),1.],A_ub=H,b_ub=v,A_eq=np.r_[target,0.][None],b_eq=np.array([1.]),
                bounds=[(-maxcoeff,maxcoeff)]*d+[(0,None)],method='highs',options={'threads':1})
        if not result.success:return None
        err=abs(A@result.x[:d])
        maximum=result.x[-1]if opt_dense else bound
        if err.max()<=maximum+5.e-6:
            ans=np.zeros(D.shape[1])
            ans[active]=result.x[:d]
            return ans
        chosen=np.unique(np.r_[chosen,np.argsort(-err)[:12]])
    return None


def report(who,side,group,tag,rows):
    file=folder(tag,who)/f'legAstraDense{side}{group}.npz'
    if not file.exists():return
    data=np.load(file)
    names=data['names'].tolist()
    D,G=columns(who,names)
    p=data['p']*1000.
    print(who,side,group,[k.replace('Response'+side+('Knee'if group=='Knee'else 'Ankle'),'')for k in names])
    def show(v,label):
        if v is None:
            print(label,'infeasible')
            return
        dense=abs(D@v)
        film=abs(G@v)
        print(label,'peak',round(float(dense.max()),3),int(dense.argmax()),
              'film',round(float(film.max()),4),'align',np.round(D[rows]@v,2),'key',v.round(2))
    for row in rows[:2]:
        out=np.einsum('k,kvc->vc',D[row],p)
        j=np.linalg.norm(out,axis=1).argmax()
        amp=np.linalg.norm(out[j])
        v=p[:,j]@out[j]/amp**2
        show(v,'original '+str(row)+' mm '+str(round(float(amp),3)))
    for subset in ([np.arange(4),np.arange(8)]if group=='Foot'else [np.arange(len(names))]):
        print('active',len(subset))
        for maximum in (1.,1.2,1.5):
            show(minimax(D,G,rows[0],maximum,subset,False),'min film '+str(maximum))
        for maximum in ((.022,.032)if group=='Foot'else (.009,.02)):
            show(minimax(D,G,rows[0],maximum,subset),'min dense '+str(maximum))
    if group=='Foot':
        names+=['ResponseRightKneeTurn','ResponseRightKneeCross','BendRightKnee155','BendRightKnee158']
        D,G=columns(who,names)
        print('fold windows',np.round(D[61046:61050],3))
        for subset in (np.r_[0:4,8:12],np.r_[0:12]):
            for mx in (1.,1.2):
                v=minimax(D,G,rows[0],mx,subset,False,maxcoeff=4.)
                show(v,'calf min film '+str(mx))


if __name__=='__main__':
    parser=parse()
    parser.add_argument('tag')
    opt=parser.parse_args()
    for who in opt.who:
        if 'Foot'in opt.group:report(who,'Right','Foot',opt.tag,[61046,61048,18221,15966,18237])
        if 'Knee'in opt.group:report(who,'Right','Knee',opt.tag,[52110,59227,28812,36061,38450])
