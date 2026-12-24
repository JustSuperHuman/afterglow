"""Original stereo workout music, printed locally from synthesizers at 48 kHz.
A 120 BPM groove aligns two measures with each rep. Each exercise begins with
a soft two-note bell. Count-ins, rests and side changes share the film timing.
"""
import numpy as np
from scipy import signal
from scipy.io import wavfile
from pathlib import Path
from program import *
import sys,re,subprocess,math

OUT=Path(__file__).resolve().parents[2]/'artifacts/color-refine/audio'
OUT.mkdir(exist_ok=True,parents=True)
FS=48000
TAU=2*np.pi

def timebase(seconds):return np.arange(round(seconds*FS),dtype=np.float32)/FS
def freq(note):return 440.*2**((note-69)/12)
def curve(x):return .5-.5*np.cos(np.clip(x,0,1)*np.pi)

def voice(key,note,duration,rng,f):
    phase=rng.uniform(.9,1.3)
    t=timebase(duration)
    a=TAU*freq(note)*t
    end=curve((duration-t)/.042)
    if key=='sub':
        plum=np.sin(a)+.246*np.sin(2*a+.67)+.144*np.sin(3*a+.37)
        bite=np.sin(4*a)+.52*np.sin(6*a)
        env=(1.-np.exp(-t*176))*np.exp(-t*2.8)*end
        return np.tanh(.98*plum+.261*np.exp(-t*17)*bite)*env
    if key=='key':
        p=.89*np.sin(a+np.sin(2*a)*.406*np.exp(-t*7.4))+.3*np.sin(2*a+.31)+.14*np.sin(3.01*a)
        chime=np.sin(4.01*a+.5)+.46*np.sin(6.1*a)
        return (p+.31*chime*np.exp(-t*18))*curve(t/.012)*np.exp(-t*3.18)*end
    if key=='pluck':
        x=np.sin(a+1.72*np.sin(a*(3 if f else 2)+.4)*np.exp(-t*9))
        x+=.36*np.sin(2.007*a+.817)+.068*np.sin(4.03*a-.23)
        return np.tanh(1.17*x)*curve(t/.004)*np.exp(-t*(7.94 if f else 7.11))*end
    if key=='pillow':
        x=.63*np.sin(a*.9983)+.59*np.sin(a*1.002+phase)+.21*np.sin(2.003*a)+.09*np.sin(3.012*a)
        return x*curve(t/.129)*curve((duration-t)/.663)*np.exp(-t*.43)
    if key=='bell':
        x=np.sin(a-.14)+.275*np.sin(2.003*a)*np.exp(-t*5)+.108*np.sin(3.99*a)*np.exp(-t*6.6)
        return x*curve(t/.006)*np.exp(-t*5.84)*end
    raise KeyError(key)

def percussion(key,rng,f):
    def filtered(t,low,high):
        v=rng.normal(size=len(t)).astype('f')
        sos=signal.butter(2,[low,high],btype='bandpass',fs=FS,output='sos')
        v=signal.sosfilt(sos,v)
        return v/(np.std(v)+.0001)
    if key=='kick':
        t=timebase(.486)
        cycles=t*(50.4 if f else 47.7)+2.46*(1.-np.exp(-t*40))+.637*(1.-np.exp(-t*369))
        core=np.sin(TAU*cycles)+.054*np.sin(2*TAU*cycles)
        dust=filtered(t,1115,6840)*np.exp(-t*278)
        return (np.tanh(core*1.63)*np.exp(-t*9.65)+dust*.271)*curve(t/.0014)*curve((.486-t)/.092)
    if key=='clap':
        t=timebase(.4)
        hit=filtered(t,491,8166)
        layers=sum(np.where(t>p,np.exp(-np.maximum(0,t-p)*271),0.)for p in [.0,.008,.015,.024])
        body=np.sin(TAU*t*181)*np.exp(-t*27)
        return (body*.21+hit*.23*(.68*layers+1.08*np.exp(-t*18.4)))*curve(t/.0009)*curve((.4-t)/.057)
    if key in ['sh','oh','tick']:
        t=timebase(.31)
        tone=filtered(t,7100 if key!='sh' else 4320,14800)
        if key=='sh':tone*=np.sqrt(t*39)*np.exp(-t*33)
        else:tone*=np.exp(-t*(20.3 if key=='oh'else 69.5))
        return tone*.31*curve(t/.0018)*curve((.31-t)/.073)
    if key=='air':
        t=timebase(1.399)
        x=filtered(t,1850,9123)
        u=np.minimum(t,1.)
        return x*.29*curve(u*.94)**3*np.exp(-np.maximum(0,t-1)*16.1)
    if key=='rim':
        t=timebase(.147)
        click=filtered(t,1300,3600)+np.sin(t*TAU*796)+.75*np.sin(t*TAU*513)
        return click*curve(t/.0012)*np.exp(-t*57)*.545

class Track:
    def __init__(self,who,cut):
        self.f=f=who=='ms-color'
        self.who=who
        self.cut=cut
        self.plan=program(who,cut)
        self.bars=self.plan[-1].end//BAR
        self.size=self.bars*FS*2
        self.rng=rng=np.random.default_rng(8779 if f else 7301)
        self.chords=([(45,57,60,64,71),(41,57,60,65,69),(36,55,60,64,67),(43,55,59,62,69)] if f else
            [(38,57,60,65,69),(34,53,57,62,65),(41,53,60,65,69),(36,55,60,64,67)])
        self.buffer={k:np.zeros((self.size,2),'f') for k in ['rhythm','keys','pad','pluck','cue','bass']}
        self.kit={name:percussion(name,rng,f) for name in ['kick','clap','sh','oh','tick','rim','air']}

    def put(self,k,t,v,g,pan=0):
        i=round(t*FS);j=min(self.size,i+len(v))
        if j<=i or i<0:return
        self.buffer[k][i:j,0]+=v[:j-i]*g*math.sqrt(.5-.5*pan)
        self.buffer[k][i:j,1]+=v[:j-i]*g*math.sqrt(.5+.5*pan)

    def note(self,chan,name,n,t,seconds,g,pan=0):
        self.put(chan,t,voice(name,n,seconds,self.rng,self.f),g,pan)

    def write_bar(self,b,section):
        t=2.*b
        f=self.f
        p=section.index
        action=section.kind=='rep'
        finish=section.kind=='finish'
        peak=(b-section.start//60)%2
        lead=section.rep==0 and not peak
        rng=self.rng
        chord=(b//2)%4
        if finish:chord=0
        key=self.chords[chord]
        root,*notes=key
        bass=root-(12 if root>=44 else 0)
        play=self.note
        def hit(n,beat,g,pan=0.):
            self.put('rhythm',t+beat/2,self.kit[n],g,pan)
        # Keep the downbeat clean. The kit thins during transitions.
        if not finish:
            for j in range(4):
                if action or j%2==0:hit('kick',j,.699 if action else .41)
                if j%2==1 and action:
                    hit('clap',j+.009,.48 if j==3 else .44,.057)
                    hit('clap',j+.033,.167,-.26)
                if action or j<2:
                    airy='oh' if (j+p+b)%3==0 or j==3 else 'tick'
                    hit(airy,j+.501,.147+(.037 if airy=='oh' else 0),.18*(-1)**j)
                    hit('sh',j+.266+rng.uniform(-.006,.006),.106 if action else .043,.42)
                    if action:hit('sh',j+.768,.122,-.46)
            if action and ((peak and p%2) or (not peak and p%2==0)):
                hit('rim',.766,.124,-.42);hit('rim',2.77,.109,.49)
            if action and peak and section.rep%4==3:
                for j in range(3):hit('clap',3.28+j*.24,.112+j*.032,.55-j*.347)
        # Syncopated bass and short Rhodes stabs between the kicks.
        if not finish:
            measures=[(.228,.387,0),(.91,.22,7),(1.246,.317,0),(1.736,.241,12)]
            if f:measures=[(.186,.414,0),(.76,.253,12),(1.132,.454,0),(1.756,.209,7)]
            if peak:measures[-1]=(1.596,.215,7)
            for i,(start,d,n) in enumerate(measures):
                if action or i in [0,2]:play('bass','sub',bass+n,t+start,d,(.452 if i%2==0 else .29)*(1 if action else .68))
        elif not peak:play('bass','sub',bass,t+.032,1.265,.37)
        for j,n in enumerate(notes):
            pan=(-.59,.29,-.255,.607)[j]
            if not finish or not peak:
                play('pad','pillow',n,t+j*.006,2.722 if not finish else 3.604,.073,pan)
            if not finish:
                for u in ([.235,1.008] if f and not peak else [.008,.766,1.257] if peak else [0,1.257]):
                    play('keys','key',n,t+u+.003*j,.89,.071 if action else .044,pan*.7)
        if action and (section.rep%4!=1 or not peak):
            a=(section.rep//2+p)%3
            line=([0,2,1,3,1,2],[2,1,3,2,0,1],[3,2,0,1,2,0])[a]
            pulse=([.0,.383,.753,1.005,1.384,1.745]if f else [.0,.25,.752,1.128,1.5,1.75])
            for i,u in enumerate(pulse):
                if peak and i in [0,4] or not peak and i==1 and section.rep%3==0:continue
                n=notes[line[i]]+(12 if f else 0)
                play('pluck','pluck',n,t+u,.63,.139*(.76 if i%2 else 1.),(-1)**i*.305)
        if lead and action:
            if b>0:self.put('rhythm',t-1.,self.kit['air'],.124)
            for i,n in enumerate([notes[1]+12,notes[2]+12]):
                play('cue','bell',n,t+.024+i*.131,.985,.143,(-1)**i*.12)
        if section.kind in ['prep','change'] and b==section.end//60-1:
            for j in range(3):play('cue','bell',74 if not f else 76,t+.5+j*.5,.29,.117)
        if not action and b==section.start//60:
            if section.start>0 and not finish:
                for i,n in enumerate([notes[2]+12,notes[0]+12]):
                    play('cue','bell',n,t+i*.152,.93,.155)
            if finish:
                self.put('rhythm',t,self.kit['kick'],.55)
                for i,n in enumerate([key[1],key[2],key[3],key[4],key[1]+12]):
                    play('cue','bell',n,t+i*.165,1.741,.225,(i-2)*.18)
                    play('keys','key',n-12,t+.57,2.27,.116)

    def render(self):
        for section in self.plan:
            for b in range(section.start//60,section.end//60):
                self.write_bar(b,section)
        bed=self.buffer
        for ch in ['keys','pluck','cue','pad']:
            signal0=bed[ch]
            for i,t in enumerate([.183,.375,.563,.75,.937,1.125]):
                n=round(t*FS)
                k=(.196 if ch=='pluck' else .094)*.67**i
                signal0[n:]+=signal0[:-n,::-1]*k
        # A discreet short stereo room. No stock recordings.
        rng=self.rng
        for ch in (0,1):
            src=bed['pluck'][:,ch]+bed['cue'][:,ch]+bed['keys'][:,ch]
            t=timebase(.873)
            rev=(rng.normal(size=len(t)).astype('f')*np.exp(-t*6.4)*curve(t/.028))
            rev=signal.sosfilt(signal.butter(2,[475,7400],fs=FS,btype='bandpass',output='sos'),rev)
            rev*=.172/np.linalg.norm(rev)
            bed['pad'][:,ch]+=signal.oaconvolve(src,rev.astype('f'))[:len(src)]
        t=timebase(2.)
        drive=(.72+.28*curve(np.mod(t,.5)/.211))[:,None]
        out=bed['rhythm']
        for b in range(self.bars):
            sl=slice(b*2*FS,(b+1)*2*FS)
            out[sl]+=bed['bass'][sl]+(bed['keys'][sl]+bed['pad'][sl]+bed['pluck'][sl])*drive+bed['cue'][sl]
        out=np.tanh(out*1.21)*.92
        out[:360]*=curve(np.linspace(0,1,360))[:,None]
        n=round(FS*(.39 if self.cut=='demo'else 1.03))
        out[-n:]*=curve(np.linspace(1,0,n))[:,None]
        file=OUT/(self.who+'-'+self.cut+'.wav')
        wavfile.write(file,FS,np.rint(out*32767).astype('<i2'))
        return file

if __name__=='__main__':
    names={'mr-color':'Ochre','ms-color':'Cobalt'}
    for cut in sys.argv[1:] or ['demo','session']:
        for who in names:
            song=Track(who,cut)
            filename=song.render()
            print(who,names[who],cut,filename,flush=True)
            del song

