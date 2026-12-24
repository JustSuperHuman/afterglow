"""Contact geometry for adapting the free arm path.
The guides follow the body in the local frame of each joint. Distances in mm.
This only defines the calibration objective. The live rig uses actual joints.
"""
from studio import *
from shoulder_path import size
from stance_guard import rules
from stance import joints,samples

class Guide:
    def __init__(self,a):
        self.a=a
        self.d=[]
        self.male=a.who=='mr-color'
    def put(self,region,bone,x,y,z,r):
        self.d.append((region,self.a.idx[bone],x,y,z,r))
    def fixed(self,region,bone,pts,both=False):
        for x,y,z,r in pts:
            self.put(region,bone,x,y,z,r)
            if both and x!=0:self.put(region,bone,-x,y,z,r)
    def at(self,region,bone,pts,sgn=1):
        dx,dy,dz=1000.*self.a.head(bone)
        for x,y,z,r in pts:self.put(region,bone,x*sgn+dx,y+dy,z+dz,r)
    def compile(self):
        self.names=np.array([d[0]for d in self.d])
        v=np.array([d[1:]for d in self.d])
        self.idx=v[:,0].astype(int);self.p=v[:,1:4];self.r=v[:,4].copy()
        return self
    def xyz(self,m):
        return (m[:,self.idx,:3,:3]@self.p[None,:,:,None])[...,0]+m[:,self.idx,:3,:][...,3]*1000.
def stationary(a,lower=True):
    G=Guide(a);M=G.male
    if M:
        G.fixed('pelvis','Hips',[(52,941,16,103),(65,907,-24,85),(45,919,53,72),(54,1020,33,94)],True)
        G.fixed('abdomen','Spine1',[(47,1110,38,98),(47,1181,33,99),(0,1158,42,119)],True)
        G.fixed('ribs','Spine2',[(61,1250,27,109),(71,1307,-4,109),(51,1355,34,125),(76,1410,-13,107),(72,1381,86,80),(78,1440,35,81),(36,1463,-23,87)],True)
        G.fixed('neck','Neck',[(0,1520,-9,68),(0,1567,-5,64)])
        G.fixed('head','Head',[(0,1610,73,73),(0,1687,85,73),(0,1710,19,100),(0,1653,-12,95),(70,1643,27,25), (0,1758,24,81)],True)
    else:
        G.fixed('pelvis','Hips',[(63,924,47,128),(97,892,60,112),(94,852,51,112),(69,923,9,101),(50,998,59,118)],True)
        G.fixed('abdomen','Spine1',[(58,1078,89,96),(37,1137,106,91),(0,1156,106,101)],True)
        G.fixed('ribs','Spine2',[(45,1226,98,96),(56,1294,65,91),(48,1348,50,103),(73,1312,150,80),(75,1365,127,77),(78,1386,32,92),(47,1416,26,76)],True)
        G.fixed('neck','Neck',[(0,1468,45,66),(0,1523,58,54)])
        G.fixed('head','Head',[(0,1572,131,64),(0,1631,123,75),(0,1656,54,96),(0,1610,46,85),(0,1710,57,87),(0,1792,19,78),(72,1611,75,26)],True)
    if lower:
        # Use the measured calf and thigh guides as well as the posterior
        # hip envelope. Discard crossed-foot-only proxy stations.
        tbl=np.asarray(rules(a,'shape43')['radius'])[:14]
        for s,sgn in zip(SIDES,[1,-1]):
            for k,(seg,z,x,y,r) in enumerate(tbl):
                group=('thigh' if k<5 else 'knee'if k<10 else 'shin')
                G.at(s[0]+group,s+('UpLeg'if seg==0 else 'Leg'),[(x,-z,y,r)],sgn)
    return G.compile()
def reach(a,s):
    G=Guide(a);M=G.male
    sgn=1 if s=='Left'else -1
    put=lambda group,joint,points:G.at(group,s+joint,points,sgn)
    upper=[[-18,2,22,72],[21,8,14,76],[74,3,4,69],[130,0,1,62],[197,-4,0,55]]if M else [[-14,2,31,68],[19,7,18,69],[66,5,7,64],[124,2,3,56],[176,0,1,50]]
    put('deltoid','Arm',upper[:2]);put('upper','Arm',upper[2:])
    fore=([[12,0,-6,48],[55,-2,-2,51],[102,-2,1,48],[146,-3,4,42],[185,-4,4,35],[224,-2,3,30],[260,0,0,27]] if M else [[10,0,-3,45],[49,-1,-2,46],[90,-2,0,43],[132,-2,1,37],[176,-3,2,32],[209,-1,1,27],[246,0,0,24]])
    put('fore','ForeArm',fore)
    scale=1. if M else .88
    put('palm','Hand',np.asarray([[17,0,-10,25],[24,-1,11,24],[46,-6,20,24],[53,-2,-18,24],[76,-3,8,23],[79,-2,-23,21],[91,-3,-37,15],[94,-3,23,15],[47,-13,36,15]])*scale)
    for finger in ('Thumb','Index','Middle','Ring','Pinky'):
        name='Hand'+finger
        if finger=='Thumb':
            put('digit',name+'2',np.array([[0,0,0,14],[15,0,1,13]])*scale)
            put('digit',name+'3',np.array([[0,0,0,12],[16,-2,0,12],[25,-2,0,9]])*scale)
        else:
            j0,j1,j2=[a.head(s+name+str(i))for i in (1,2,3)]
            u,v=[abs(x[0])*1000 for x in (j1-j0,j2-j1)]
            r=(10. if finger!='Pinky'else 8.7)*scale
            tip=(16. if finger=='Pinky'else 20.)*scale
            put('digit',name+'1',[[1.,0.,0.,r+1],[u*.37,0,0,r],[u*.72,0.,0.,r]])
            put('digit',name+'2',[[0,0,0,r],[v*.51,0.,0.,r-.35]])
            put('digit',name+'3',[[0,0,0,r-.55],[tip*.52,-1,0,r-.65],[tip,-1.,0.,r-1.35]])
    return G.compile()
