"""Deltoid insertion, upper arm tissue resting on the thorax and the
deltopectoral groove. No sculpt displacement on the axillary opening.
Works on either actor, no anatomy or animation cache used at playback.
"""
from brachium import *

class Upper(Brachium):
    def __init__(self,a,o,side,sgn):
        super().__init__(a,o,side,sgn)
        x,y,z=self.x,self.y,self.z
        u,v=self.u,self.v
        self.part=side+'UpperContour'
        # Fade out along the membrane between the trunk and the upper arm.
        # Avoid displacing the compressed, oppositely-facing skin inside it.
        protect=step((x-36.)/65.) + step((y+48.)/67.)
        self.allow=np.clip(protect,0.,1.)
        self.allow=np.maximum(self.allow,step((z-55.)/53.)*step((y+96.)/53.))
        self.allow*=step((x+54.)/42.)
        self.weight*=self.allow
        self.cleft*=0.
        self.fairness*=self.allow
        self.artifact*=self.allow
        # Follow the diagonal interval between the anterior fibres of
        # deltoid and pectoralis major down to their humeral insertions.
        # Keep its two neighbouring crests broad, and retain a soft bottom.
        front=step((z-(28. if self.fem else 70.))/(34. if self.fem else 47.))
        gate=band(y,-103.,-66.,-17.,19.)*band(x,-79.,-33.,44.,92.)*front
        k=x+.99*y+44. if not self.fem else x+.99*y+48.
        channel=gate*(-6.7*bell(k,1.,15.)+4.9*bell(k,42.,29.)+2.2*bell(k,-32.,25.))
        # Curved lateral edge and the two changes in slope surrounding
        # the insertion, with a very shallow separation up the fibre fan.
        taper=band(x,-25.,12.,189.,238.)*step((v+.27)/.53)
        arc=bell(x,67.+8.*u,37.)
        seam=bell(x,143.-50.*u*u-18.*u,18.)
        self.rim=taper*((5.2*arc-2.7*seam)*(.76+.24*v)
             +2.8*bell(x,61.,43.)*bell(u,.79,.23))
        # The anterior bundle rolls over the long head of biceps. Increase
        # its projected width without making a hard ring around the arm.
        waist=step((z-(0 if self.fem else 51.))/(38 if self.fem else 53))
        fan=band(x,-17.,24.,100.,137.)*band(y,-81.,-59.,23.,59.)*waist
        ridge=fan*bell(x+.46*y,41.,29.)
        self.slot=o.slot*self.male*channel
        self.front=o.lobe*(ridge*4.9+4.2*fan*bell(x,54.,31.))*self.male
        self.pullfront=fan*o.lobe*3.1
        self.soften=np.maximum(gate,fan)
        # Divide the biceps and the brachialis, round the flat lower belly
        # and keep an oblique line at the triceps tendon.
        lat=band(x,87.,132.,234.,267.)
        soft=step((y+65.)/33.)
        self.contour=lat*self.male*soft*(
            -3.2*bell(u,.55,.153)*step((v-.08)/.41)*bell(x,175.,46.)
            +3.95*bell(u,.94,.16)*bell(x,177.,37.)
            +1.82*bell(u,-.52,.20)*step((v-.11)/.33)*bell(x,174.,39.)
            -1.7*bell(u,-.83,.16)*bell(x,213.,29.))
        # The site of maximum compression lies on the medial side of the
        # triceps, slightly behind the bone. Move the surface away from
        # the lateral ribs there, restoring fullness towards the front.
        d=band(x,48.,122.,233.,282.)*step((-y-7.)/62.)
        cut=step(((30. if self.fem else 72.)-z)/64.)
        self.hr=d*cut
        self.edge=d*step((z-(6. if self.fem else 39.))/39.)
        self.wrap=step((x-11.)/96.)*step((197.-x)/85.)*step((-y+6.)/48.)*step((y+117.)/39.)
        self.wrap*=step((z-(2. if self.fem else 48.))/(30. if self.fem else 44.))
        self.impact=bell(x,177.,55.)*band(x,51.,102.,203.,263.)*v.clip(0.,1.)
        self.weight=np.maximum.reduce((self.weight,self.hr,self.edge,self.wrap,self.impact,
            self.soften,lat*soft,taper))
        # Soften the acromioclavicular highlight on the way into the fan.
        self.precrease=band(x,-74.,-42.,26.,54.)*band(y,-81.,-33.,37.,69.)*front
        self.weight=np.maximum(self.weight,self.precrease)
        self.muscle=lat*bell(u,.90,.27)*soft
        # Upper medial surface only. The actual closing direction is
        # evaluated in the ribcage frame so an external rotation doesn't
        # transfer the bulge to the outside of the arm.
        mid=bell(x,121. if self.fem else 111.,38.)*band(x,42.,79.,159.,202.)
        front=step((z-(-27. if self.fem else 7.))/(53. if self.fem else 55.))
        med=band(y,-117.,-72.,-43.,-11.)
        self.inner=mid*front*med
        self.flat=band(x,77.,117.,185.,229.)*step((-y-24.)/40.)
        # Posterior triceps into shallow, longitudinal tendon plane.
        self.rear=band(x,58.,88.,205.,246.)*step((-z-8.)/43.)*bell(x,183.,36.)
        self.articulation=band(x,76.,142.,232.,268.)
        self.weight=np.maximum.reduce([self.weight,self.inner,self.flat,self.rear])
    def sculpt(self,act,low):
        o=self.o
        dx=super().sculpt(act,low)*self.allow[:,None]
        d=(self.rim*o.peak*self.male+self.contour*o.separate)
        dx+=d[:,None]*self.radial
        dx[...,2]+=self.slot+self.front
        dx[...,0]+=self.sgn*(self.pullfront+low*o.valley*self.wrap)
        # Redistribute soft volume sideways on contact, allowing the
        # elbow pole to run closer to the torso without burying the arm.
        val=low*(o.press*self.hr-o.lip*self.edge-o.taper*self.impact)
        dx[...,1]+=val
        dx[...,2]+=low*(1.6*self.muscle+o.press*.32*self.hr*self.u)
        return dx
    def fair(self,q):
        o=self.o
        mild=self.op.smooth(q,o.fine)
        wide=self.op.smooth(q,o.size)
        # Avoid hard ripples where the arm and pectoral fairing zones meet.
        fine=np.maximum(self.fairness*o.fair,self.precrease*o.clavicle)
        medium=np.maximum(self.artifact*o.broad,self.precrease*.63*o.clavicle)
        dx=(mild-q)*fine[:,None]+(wide-mild)*medium[:,None]
        return dx
    def smooth(self,q):
        o=self.o
        r=super().smooth(q)
        b=o.neutral+(1.-o.neutral)*self.articulation*.32
        return r*b[:,None]
    def apply(self,M,q,ref):
        o=self.o
        off=super().apply(M,q,ref)
        if o.neutral==1 and o.fill==0 and o.rear==0:return off
        b=frames(self.a,self.side,M)
        D=b['D']
        h=-D[:,1:2]
        low=step((h-.37)/.59)
        # At shoulder height the existing press sculpt already has the
        # correct thoracic volume. Blend away the unloaded cap gradually.
        high=step((.17-h)/.88)
        base=o.neutral+(1.-o.neutral)*self.articulation*.32
        strength=low+(1.-low)*(base*(1.-high*.78))
        off*=strength[...,None]
        # Move the medial upper arm only where the tissue is anterior to
        # its existing contact with the latissimus. No cross-surface blur.
        pressure=step((h-.64)/.31)*step((D[:,0:1]+.38)/.49)*step((.66-D[:,0:1])/.34)
        pad=o.fill*(.91 if self.fem else 1.)
        close=self.inner*pressure*pad
        off[...,0]-=self.sgn*close
        off[...,1]-=.15*close
        off[...,2]+=close*.31+o.rear*strength*self.rear
        return off
if __name__=='__main__':
    p=parser()
    for k,v in [('slot',1.),('press',9.1),('peak',1.),('lobe',1.),('clavicle',1.17),('valley',4.),
                 ('separate',1.),('lip',1.6),('taper',1.8),('neutral',1.),('fill',0.),('rear',0.)]:p.add_argument('--'+k,type=float,default=v)
    with threadpool_limits(limits=1,user_api='blas'):project_group(p.parse_args(),Upper)
