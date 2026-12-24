"""Add a small number of symmetric nonlinear pose responses in difficult directions.

Select relative-rotation entries by how independently they can steer a fold.
The reference exercise poses receive high preservation weight. Use the same
bounded matrix projection as the existing rig, including its neutral zero.
"""
from studio import *
from rig import control_names
from fit import apply_patch

def selection(a,M,X,cut,active,group='Hip',count=3,ridge=.00035,hold=100.):
    gates={
      'Hip': [('UpLeg','UpLeg'),('UpLeg','OtherUpLeg'),('OtherUpLeg','UpLeg')],
      'Knee':[('Leg','Leg'),('UpLeg','Leg')],
      'Shoulder':[('Arm','Arm'),('Shoulder','Arm'),('Arm','Shoulder')],
      'Elbow':[('ForeArm','ForeArm'),('Arm','ForeArm'),('Hand','ForeArm')],
      'Wrist':[('Hand','Hand'),('ForeArm','Hand'),('Hand','ForeArm')],
      'Ankle':[('Foot','Foot'),('Leg','Foot')]
    }[group]
    def role(j,k):
        if k.startswith('Other'):return SIDES[1-j]+k[5:]
        return SIDES[j]+k
    def origin(k):
        i=a.idx[k]
        if i not in matrices:matrices[i]=relative(M,i,a.parents[i])
        return matrices[i]
    matrices={}
    ctrl=sum((control_names(a,group,s)for s in SIDES),[])
    if group=='Hip':ctrl+=control_names(a,'Waist','')
    known={(r['joint'],r['axis'],r['to'],r.get('gate'),r.get('along'))for r in a.features}
    candidates=[];columns=[]
    for bone,gate in gates:
        for c in range(3):
            for u in range(3):
                for v in range(3):
                    label=(bone,u,v,gate,c)
                    if (role(0,bone),u,v,role(0,gate),c) in known:continue
                    Y=[]
                    for j in [0,1]:
                        d=origin(role(j,bone))[:,v,u]
                        t=origin(role(j,gate))[:,c,c]
                        Y.append(((1.-d)*.5 if u==v else d)*((1.-t)*.5)**2)
                    candidates.append(label)
                    columns.append(np.stack(Y,axis=1))
    pool=np.stack(columns,1).astype(float)
    F=X[:,[a.names.index(k) for k in ctrl]].astype(float)
    # Ridge regularization prevents near-identical controls producing opposing
    # displacements when they are evaluated on a new motion.
    W=np.ones(len(F))/len(F);W[:cut]+=hold/cut
    selected=[]
    delta=pool.reshape(len(F),-1)
    for it in range(count):
        V=np.linalg.inv((F.T*W)@F+np.eye(F.shape[1])*ridge)
        comp=V@((F.T*W)@delta)
        diff=(delta-F@comp).reshape(pool.shape)
        gram=np.einsum('nki,nkj,n->kij',pool,diff,W,optimize=True)+np.eye(2)*ridge
        inv=np.linalg.inv(gram)
        rem=diff[active].transpose(1,0,2)
        b=np.sum(rem*(rem@inv),axis=2)
        covered=np.sum((F[active]@V)*F[active],1)
        merit=np.log1p(b/(covered[None,:]+12.)).sum(-1)
        for q in selected:merit[q]=-1.
        best=int(merit.argmax())
        if merit[best]<.0001:break
        selected.append(best)
        F=np.column_stack([F,pool[:,best]])
        print(group,'support',it,candidates[best],round(merit[best],3),'film peak',round(abs(pool[:cut,best]).max(),4),flush=True)
    descriptors=[]
    for pick in selected:
        bone,u,v,gate,c=candidates[pick]
        for j in [0,1]:
            name=f'Response{SIDES[j]}{group}Guard{pick:02}'
            descriptors.append(dict(shape=name,joint=role(j,bone),axis=u,to=v,gate=role(j,gate),along=c))
    assert len(a.names)+len(descriptors)<=256
    return descriptors
def install(a,folder,label,descriptors):
    if not descriptors:return
    names=[r['shape']for r in descriptors]
    assert not set(a.names)&set(names)
    path=folder/f'02-{label}-supports.npz'
    d=np.zeros((len(names),0,3),np.float32)
    np.savez(path,names=names,descriptors=json.dumps(descriptors),ix=np.zeros(0,int),p=d,n=d)
    apply_patch(a,path)

