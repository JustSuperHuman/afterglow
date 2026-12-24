"""Machined exercise hardware shared by the real-time and path-traced cameras."""
from atelier import *
from math import sin,cos,pi

class Lathe:
    def __init__(self):
        self.bank={}
    def strip(self,i,profile,invert=1,n=80):
        v,nr,f=self.bank.setdefault(i,([],[],[]))
        t=np.arange(n)*2*pi/n
        x=np.cos(t)
        z=-np.sin(t)
        for (r0,y0),(r1,y1) in zip(profile,profile[1:]):
            dr=r1-r0;dy=y1-y0
            if abs(dr)+abs(dy)<1.e-6:continue
            ix=len(v)
            for r,y in [(r0,y0),(r1,y1)]:
                v.extend(np.stack([x*r,x*0+y*invert,z*r],1)/1000)
                nr.extend(norm(np.stack([x*dy,x*0-dr*invert,z*dy],1)))
            for k in range(n):
                j=ix+k;h=ix+(k+1)%n
                if r0>0:f.append([j,h,h+n][::invert])
                if r1>0:f.append([j,h+n,j+n][::invert])
    def finish(self,path):
        materials=[
            ('Pressed rubber', [.014,.019,.026],.07,.57),
            ('Ceramic shoulder',[.041,.052,.066],.29,.37),
            ('Ochre inset',[.92,.522,.035],.26,.34),
            ('Satin nickel',[.54,.613,.657],.84,.31),
            ('Socket',[.004,.006,.01],.31,.56),
            ('Knurled grip',[.235,.285,.33],.76,.46),
        ]
        g=Glb.__new__(Glb)
        g.blob=b'';g.added={}
        g.gltf=gl={'asset':{'version':'2.0'},'nodes':[{'name':'Studio hardware','mesh':0,'extras':{'afterglow_front_face':'ccw'}}],'scenes':[{'nodes':[0]}],'scene':0,
              'meshes':[{'primitives':[]}],'buffers':[{'byteLength':0}],'bufferViews':[],'accessors':[],'materials':[]}
        for name,c,metal,r in materials:
            gl['materials'].append({'name':name,'extras':{'afterglow_pbr':True},'pbrMetallicRoughness':{'baseColorFactor':[*c,1],'metallicFactor':metal,'roughnessFactor':r}})
        for i,(v,nr,f) in self.bank.items():
            gl['meshes'][0]['primitives'].append({'attributes':{'POSITION':put(g,v,bounds=True),'NORMAL':put(g,nr)},'indices':put(g,np.array(f).ravel(),5125),'material':i})
        g.save(path)

def dumbbell(dest,r=15.2,w=61):
    body=Lathe();s=body.strip
    s(5,[(r,-w),(r,w)])
    for side in [1,-1]:
        s(3,[(r,w-9),(r+1,w-8),(r+1,w-4),(20,w-3),(21,w)],side)
        s(1,[(20,w),(52,w),(58,w+1.2)],side)
        s(0,[(58,w+1.2),(66,w+1.2),(69,w+2),(71,w+4),(72,w+7),(72,w+40),(71.6,w+41)],side)
        s(2,[(71.6,w+41),(71.7,w+43.2)],side)
        s(0,[(71.7,w+43.2),(72,w+44),(72,w+47),(71,w+50),(69,w+53),(66,w+54.5),(63,w+55),(57.5,w+55),(56,w+54),(55,w+52)],side)
        s(1,[(55,w+52),(54,w+51.8),(29,w+51.8),(27,w+53.3),(25,w+53.4)],side)
        s(4,[(25,w+53.4),(24,w+52),(21,w+52)],side)
        s(2,[(21,w+52),(20,w+53),(17.8,w+53)],side)
        s(3,[(17.8,w+53),(16,w+54),(10,w+54),(9,w+53)],side)
        s(4,[(10,w+52.9),(0,w+52.9)],side,6)
    body.finish(dest)

def barbell(dest,r=14,radius=210):
    body=Lathe();s=body.strip
    s(3,[(r,-570),(r,570)])
    for side in [1,-1]:
        s(5,[(r,126),(r+.32,127),(r+.32,488),(r,489)],side)
        s(1,[(r,545),(25,548),(26,571),(33,572),(34,575)],side)
        base=radius
        s(0,[(33,575),(base-6,575),(base-2,577),(base,581),(base,619),(base-3,623),(base-6,625),(base-16,625)],side)
        s(2,[(base-16,625),(base-20,625)],side)
        s(0,[(base-20,625),(base-27,625),(base-32,616),(base*.46,616),(base*.42,622),(42,622)],side)
        s(3,[(42,622),(40,624),(29,624),(28,626),(28,765),(25,768),(20,768)],side)
        s(1,[(20,768),(18,766),(0,766)],side)
        s(2,[(28,643),(30,644),(30,654),(28,655)],side)
    body.finish(dest)

def generate(who,folder):
    folder.mkdir(exist_ok=True,parents=True)
    data=json.loads((W/'sources'/who/'curl.json').read_text())['hardware']
    for i,parts in enumerate(data):
        dumbbell(folder/f'dumbbell{i}.glb',parts[0][0]*1000,(parts[2][2]-.0275)*1000)
    for name in ['row','deadlift','overhead']:
        src=W/'sources'/who/(name+'.json')
        if not src.is_file():continue
        data=json.loads(src.read_text())['hardware'][0]
        barbell(folder/(name+'.glb'),data[0][0]*1000,data[1][0]*1000)
if __name__=='__main__':
    for who in PAIR:generate(who,W/'sources'/who/'kit')
