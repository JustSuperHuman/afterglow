"""Anatomical creases and stretch, using paired motion and preserved exercise controls."""
from finger_web import *
from light_direction import take_data
from stance import live
from form_support import selection,install
import argparse,time,torch

def region(a,group,side):
    p=Patch(a,group,side)
    if group in ('Pelvis','Waist'):
        pairs=[('Waist' if group=='Pelvis' else 'Pelvis','')]
    else:
        b={'Shoulder':['Elbow'],'Elbow':['Shoulder','Wrist'],'Wrist':['Elbow','Digits'],
           'Digits':['Wrist'],'Ankle':['Knee','Toes'],'Knee':['Hip','Ankle'],'Toes':['Ankle']}
        pairs=[(k,side)for k in b.get(group,[])]
    for part,s in pairs:
        for key in control_names(a,part,s):
            if part in ('Shoulder','Digits') and group!='Digits':
                if not key.startswith('Response'):continue
                if part=='Digits' and 'Thumb' not in key and 'Base' not in key:continue
            if key not in p.names:p.names.append(key)
    p.cols=[a.names.index(k)for k in p.names]
    x,y,z=p.p.T;u=abs(x);v=y-a.hh*1000.
    safe=(p.vertices>=a.offsets[1])&(p.vertices<a.offsets[4])
    if group=='Shoulder':
        p.mask=step((u-73.)/42.)*step((383.-u)/47.)*step((v+240.)/58.)*step((159.-v)/65.)
    if group=='Digits':p.relax=[side+'Hand']+[a.joints[k]for k in joint_ids(a,side).ravel()]
    if group=='Elbow':p.mask*=step((u-289.)/58.)
    if group=='Waist':p.mask*=step((y-a.hy*1000.+29.)/73.)
    if group=='Knee':p.mask*=step((y-147.)/118.)
    if group=='Wrist':p.mask=np.maximum(p.mask,step((u-a.hand*1000.+132.)/65.)*step((a.hand*1000.+96.-u)/27.))
    p.mask*=safe
    return p

def coverage(a,o,M0,W0):
    """Include actual high-rate contact poses inside each controlled region."""
    from cycle_eval import Reader
    reader=Reader(a,o.library)
    data=np.load(W/'metrics'/f'{a.who}-{o.risk}.npz')
    rows=data['rows']
    faces=data['iv']
    good=data['span']<o.distance
    contacts=[];members=[]
    for group in o.groups:
        for side in ([''] if group in ('Pelvis','Waist')else o.sides):
            p=region(a,group,side)
            where=np.full(len(a.P),-1,int)
            where[p.vertices]=np.arange(p.n)
            gate=where[faces]
            live=(gate>=0).all(1)&(p.mask[gate].max(1)>.16)&good
            hits=np.unique(rows[live])
            if not len(hits):continue
            loc=np.unique(gate[live])
            contacts.append(hits)
            members.append((p.id,hits,loc,faces[live]))
            print('library',p.id,'affected',len(hits),'pairs',int(live.sum()),'sites',len(loc),flush=True)
    if not contacts:return M0,W0,{}
    choice=np.unique(np.concatenate(contacts))
    m=reader.matrices(choice);w=complete_weights(a,m,reader.coefs(choice),reader.spec['shapes'])
    examples={}
    for name,ids,loc,orig in members:
        examples[name]=(np.searchsorted(choice,ids)+len(M0),loc)
    return np.concatenate([M0,m]),np.concatenate([W0,w]),examples

def audit_patch(p):
    found=getattr(p,'checker',None)
    if found is None:
        if getattr(p,'skip_check',False):return None
        found=Surface(p.p,p.faces)
        p.checker=found
    return found

def local_counts(q,surf,p,bound):
    h,idx=record(q,surf.edges,surf.f,surf.nodes,1500)
    for i in np.flatnonzero(h):
        if h[i]>1500:t,v=surf.pairs(q[i])
        else:
            l,r=idx[i,:h[i]].T
            t,v=surf.edges[l],surf.f[r]
        d=np.linalg.norm(p.p[t].mean(1)-p.p[v].mean(1),axis=1)
        legal=(p.mask[t].max(1)+p.mask[v].max(1)>.035)&(d<bound)
        h[i]=legal.sum()
    return h

def lock(film,motion,values,cap,verbose=False):
    # Shrink only the combinations active in the exercises. A shot at rest
    # must have exactly the same neutral form and joint/prop relationship.
    if not cap:return values
    from scipy.linalg import eigh
    F=film.astype(float);G=motion.astype(float)
    H=G.T@G/len(G)+np.eye(G.shape[1])*.00017
    e,P=eigh(F.T@F/len(F),H)
    D=values.reshape(len(e),-1).astype(float)
    C=np.linalg.solve(P,D)
    idx=np.unique(np.r_[np.arange(0,len(F),9),diverse(F,27)])
    def test(lam,sample):
        V=P@(C/(1.+np.maximum(e,0.)*lam)[:,None])
        peak=[]
        for j in range(0,len(sample),76):
            v=(sample[j:j+76]@V).reshape(-1,3)
            peak.append(np.max(np.sum(v*v,axis=1)))
        return np.sqrt(max(peak)),V
    alpha=0.
    start,_=test(alpha,F[idx])
    while True:
        worst,V=test(alpha,F[idx])
        if worst<=cap or alpha>1.e11:
            worst,V=test(alpha,F)
            if worst<=cap or alpha>1.e11:break
        alpha=max(.5,alpha*min(8.,max(1.7,(worst/cap)**1.4)))
    if verbose:print('protect',round(alpha,3),'peak',round(start,4),'to',round(worst,4),flush=True)
    return V.reshape(values.shape).astype('f')
def metrics(a,p,M,X,cut,o):
    S=region_values(p)
    edges=S[5];faces=S[6]
    me=S[7];mf=S[8]
    tiny=p.group=='Digits'
    law=(edges>=(.21 if tiny else 1.5))&(me>.017)
    fair=(faces>(.056 if tiny else 2.5))&(mf>.017)
    skin=Skin(a,p.ix)
    counter=torch.zeros((2,8),device=DEFAULT_DEVICE)
    ranking=[]
    contacts=[]
    audit=audit_patch(p) if o.count_contacts else None
    for off in range(0,len(M),56):
        sub=slice(off,off+56)
        v,N=skin.evaluate(M[sub],X[sub])
        e,b,c,V=measure(v*1000.,N,S)
        hot=torch.stack([((e>2.)&law).sum(1),((e<.35)&law).sum(1),
                ((c<0.)&fair).sum(1),((b<.1)&fair).sum(1),
                ((V<.1)&fair).sum(1),((c<.7071)&fair).sum(1),
                ((((e-1.93).relu()**2+(.37-e).relu()**2)*law).sum(1)),
                ((((.14-b).relu()**2+(.46-c).relu()**2)*fair).sum(1))],1)
        u=max(0,cut-off)
        counter[0]+=hot[:u].sum(0);counter[1]+=hot[u:].sum(0)
        ranking.append(hot)
        if audit:contacts.append(local_counts(to_np(v),audit,p,o.distance))
    counts=to_np(counter)
    score=[4.,4.,21.,11.,16.,.00025,12.,18.]
    danger=to_np(torch.cat(ranking))@score
    grade=counts@score
    if o.robust:
        # Hard constraints must remain satisfied in the controlled exercises.
        # Leave the small guard band available when helping other movements.
        grade[0]=counts[0,:5]@np.asarray(score[:5])+.015*counts[0,5]+.0007*grade[0]
    # Quantized counts for submillimetre webbing cannot usefully outweigh
    # every external pose. Tiny skin triangles have a separate, tighter pass.
    grade=grade[0]*(13. if o.micro and tiny else 10000.)+grade[1]
    if contacts:
        h=np.concatenate(contacts).astype(float)
        cost=9.*(h>0)+np.sqrt(h)+.035*h
        danger+=cost*o.count_contacts
        grade+=o.count_contacts*(cost[:cut].sum()*1000.+cost[cut:].sum())
        print('crossings',p.id,int(h.sum()),'poses',int((h>0).sum()),'shot',int(h[:cut].sum()),flush=True)
    print('quality',p.id,np.round(counts,3).tolist(),'score',round(grade,2),flush=True)
    return grade,danger

def patch(a,group,side,M,X,cut,o,folder):
    p=region(a,group,side)
    t=time.monotonic()
    if o.focus_shots:hot,sites=probe(a,p,o,M[:cut],X[:cut],cut)
    else:hot,sites=probe(a,p,o,M,X,cut)
    crowded=o.examples.get(p.id)
    if crowded is not None:
        rows,affected=crowded
        sites=np.union1d(sites,affected)
        hot=np.union1d(hot,cut+rows[:o.part])
    if not len(sites):return
    restrict(p,sites,o)
    F=X[:,p.cols].astype('d')
    ctrl=len(p.cols)
    print(a.who,p.id,'vertices',p.n,'shape channels',ctrl,flush=True)
    o.bound=82. if group in ('Waist','Pelvis')else (16. if group in ('Digits','Wrist')else 77.)
    if o.distance:o.bound=o.distance
    bestscore,priority=metrics(a,p,M,X,cut,o)
    if o.report or bestscore<.14:return
    val=bestscore
    limit=o.hold
    reference=np.unique(np.r_[diverse(F[:cut],o.work),cut+diverse(F[cut:],o.keep)])
    dp=np.zeros((ctrl,p.n,3),'f')
    best=dp.copy();o.barriers={};o.contact_rows=None
    for n in range(o.rounds):
        if n:hot,_=probe(a,p,o,M,X,cut)
        most=np.argsort(-priority)[:min(o.part,np.count_nonzero(priority))]
        sel=np.unique(np.r_[reference,hot,most,np.array([k[0]for k in o.barriers],int)])
        if o.pressure:
            o.contact_rows=clear_contact(a,p,M,X,sel,o)
        dx=train(a,p,M,X,cut,sel,o)
        v=lock(F[:cut],F[cut:],dp+dx,limit,True)
        if o.robust:
            v0=v
            v=dp+(v0-dp)*o.rate
        a.morphs()[np.ix_(p.cols,p.ix)]+=(v-dp)*.001
        dp=v
        score,priority=metrics(a,p,M,X,cut,o)
        if score<bestscore:
            bestscore=score;best=dp.copy()
        if bestscore<.11 or score>(7. if o.robust else 1.45)*val:break
    a.morphs()[np.ix_(p.cols,p.ix)]+=(best-dp)*.001
    if not np.any(best):return
    dp=best
    sample=np.unique(np.r_[sel,diverse(F,74)])
    dn=shade(a,p,M,X,sample,np.where(sample<cut,2.4,1.),SimpleNamespace(rounds=4,ridge=.092))*o.shade
    dn=lock(F[:cut],F[cut:],dn,o.normal_hold,True)
    ok=(np.abs(dp).max((0,2))>.00012)|(np.abs(dn).max((0,2))>.00009)
    a.morphs('NORMAL')[np.ix_(p.cols,p.ix)]+=dn
    path=folder/(o.dest+'-'+p.id+'.npz')
    assert not path.exists()
    np.savez_compressed(path,ix=p.ix[ok],rawIndex=p.vertices[ok],names=p.names,p=dp[:,ok]*.001,n=dn[:,ok])
    print(p.id,'saved',int(ok.sum()),'score',round(val,2),'to',round(bestscore,2),'sec',round(time.monotonic()-t,1),flush=True)

def run(a,o,folder):
    M0,W0,rows=live(o.cap,a.who)
    W0=complete_weights(a,M0,W0)
    o.examples={}
    if o.library:M0,W0,o.examples=coverage(a,o,M0,W0)
    if o.fingers:
        from app_profile import configure_grip
        from finger_settle import move as contour_hand
        configure_grip(a,o.fingers)
        M0=contour_hand(a,M0,a.profile['GripTravel'][0])
        W0=coefficients(a,M0,4)
    m,w,l=take_data(a,o.motion)
    cut=len(m)
    M=a.canonical(np.concatenate([m.astype(float),M0]),'Hips').astype('f')
    X=np.concatenate([complete_weights(a,m,w),complete_weights(a,M0,W0)])
    if o.support:
        if o.report or len(o.groups)!=1:
            raise ValueError('choose one target region on a newly named working copy')
        group=o.groups[0]
        driver='Hip' if group in ('Waist','Pelvis') else group
        focus=[]
        for side in (['']if group in ('Waist','Pelvis')else o.sides):
            p=region(a,group,side)
            p.skip_check=True
            _,risk=metrics(a,p,M,X,cut,o)
            if p.id in o.examples:risk[cut+o.examples[p.id][0]]+=30.
            hot=np.flatnonzero(risk[cut:]>.004)+cut
            focus.extend(hot[np.argsort(-risk[hot])[:o.part*2]])
        if focus:
            desc=selection(a,M,X,cut,np.unique(focus),group=driver,count=o.support,
                           ridge=o.ridge,hold=max(.2,o.hold_film*.65))
            install(a,folder,o.dest,desc)
            X=complete_weights(a,M,X)
    for group in o.groups:
        for side in (['']if group in ('Waist','Pelvis')else o.sides):
            patch(a,group,side,M,X,cut,o,folder)
            torch.cuda.empty_cache()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('who',choices=PAIR);p.add_argument('source');p.add_argument('dest')
    p.add_argument('--cap',default='set67');p.add_argument('--motion',default='staged34')
    p.add_argument('--groups',nargs='+',default=['Shoulder','Elbow','Wrist','Digits','Knee','Ankle','Toes','Waist'])
    p.add_argument('--sides',nargs='+',default=SIDES)
    p.add_argument('--report',action='store_true')
    p.add_argument('--micro',action='store_true')
    p.add_argument('--focus-shots',action='store_true')
    p.add_argument('--support',type=int,default=0);p.add_argument('--robust',action='store_true')
    p.add_argument('--rate',type=float,default=1.)
    p.add_argument('--library')
    p.add_argument('--fingers')
    p.add_argument('--risk')
    p.add_argument('--count-contacts',type=float,default=0.)
    p.add_argument('--distance',type=float,default=0.)
    for k,v in dict(hold_film=1200.,hold=.14,normal_hold=.008,pressure=.21,margin=.105,
        length=1.43,area=2.34,low=.376,high=1.86,align=.52,under=.16,limit=1.68,film=5.,
        shade=.61,scale=.71,ridge=.00067,rounds=2,part=56,work=18,keep=41,iters=81,rings=4).items():
        p.add_argument('--'+k.replace('_','-'),type=type(v),default=v)
    o=p.parse_args();o.keep_planes=True
    if o.library or o.count_contacts:assert o.distance>0.
    torch.set_num_threads(4);set_num_threads(4)
    with threadpool_limits(limits=1,user_api='blas'):
        a,folder=(ready(o.who,o.source),None)if o.report else start(o.who,o.source,o.dest)
        run(a,o,folder)
