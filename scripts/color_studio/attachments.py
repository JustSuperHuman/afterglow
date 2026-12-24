"""Review the external head and attachments at their actual skin transforms.
Use a neutral expression. The body mesh already includes Mr Color's face.
"""
from studio import *

class Attachment:
    def __init__(self,a,names):
        g=a.g.gltf
        self.offsets={};pos=[];tri=[];joints=[];weight=[];start=0
        for n in g['nodes']:
            name=n.get('name')
            if 'mesh' not in n or name not in names:continue
            block=start
            for part in g['meshes'][n['mesh']]['primitives']:
                at=part['attributes']
                get=lambda k:a.g.accessor(at[k])
                P=get('POSITION')
                tri.append(start+a.g.accessor(part['indices']).reshape(-1,3).astype(int))
                pos.append(P)
                assert '_DQS' not in at
                joints.append(get('JOINTS_0'))
                weight.append(get('WEIGHTS_0'))
                start+=len(P)
            self.offsets[name]=(block,start)
        assert start
        self.p=np.concatenate(pos,0)
        self.f=np.concatenate(tri,0)
        self.J=np.concatenate(joints,0).astype(int)
        self.w=np.concatenate(weight,0)
        self.w=self.w/self.w.sum(1,keepdims=True)
    def evaluate(self,m,ids=None):
        if ids is None:ids=slice(None)
        p=np.c_[self.p[ids],np.ones(len(self.p[ids]))]
        j=self.J[ids];w=self.w[ids]
        active=np.unique(j)
        out=np.zeros((len(m),len(p),3),np.float32)
        for k in active:
            weight=np.sum(np.where(j==k,w,0.),axis=1)
            mask=weight>1.e-7
            out[:,mask]+=np.einsum('bij,kj->bki',m[:,k,:3,:],p[mask]*weight[mask,None])
        return out
def head(a,extra=False):
    names=(['Head']+(['Eyes','Dance eyelids','Lashes']if extra else [])) if a.who=='ms-color' else (['Hair','Headband']+(['Eye','Teeth','Tongue']if extra else []))
    return Attachment(a,names)
