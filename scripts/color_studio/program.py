"""Single 30 fps cut list shared by the score, timer, equipment cues and camera edit."""
from setlist import *
from dataclasses import dataclass

FPS=30
BAR=60
REP=120
TURN={'curl':60,'squat':60,'lunge':60,'row':60,'press':69,'wide':55,'arnold':60,'deadlift':64}
@dataclass(frozen=True)
class Chapter:
    kind:str
    start:int
    frames:int
    index:int
    move:Move
    rep:int=0
    passes:int=0
    lens:int=0
    @property
    def end(self):return self.start+self.frames
    @property
    def lead(self):
        if self.move.slug!='lunge':return ''
        return ('Right' if not self.lens%2 else 'Left')+' leg forward'
    @property
    def lower(self):return self.lead or self.move.kit
    def take(self,i):
        if self.kind=='finish':return 1,119
        if self.kind=='prep':return (i//120)%2 if self.move.slug!='lunge' else 0,i%120
        if self.kind=='change':return 1,i%120
        return self.lens,i%120

def program(who,cut):
    items=[]
    short=cut=='demo'
    count=2 if short else 8
    def add(kind,frames,j,move,rep=0,lens=0):
        start=items[-1].end if items else 0
        items.append(Chapter(kind,start,frames,j,move,rep,count,lens))
    for j,move in enumerate(programs[who]):
        if not short:add('prep',4*BAR,j,move)
        for r in range(count):
            if move.slug=='lunge':
                if r==count//2 and not short:add('change',2*BAR,j,move,rep=r,lens=1)
                lens=int(r>=count//2)+(0 if short else 2*(r%2))
            else:lens=r%2 if short else (0,1,2,3,1,0,2,1)[r]
            add('rep',REP,j,move,r,lens)
    if not short:add('finish',2*BAR,j,move,count-1,1)
    assert items[-1].end==30*(40 if short else 208)
    return items

def markers(who,cut):
    """The start of each movement and the side change remain seekable."""
    items=program(who,cut)
    cuts=[item for item in items if item.kind in ('prep','change','finish') or
          (cut=='demo' and item.kind=='rep' and item.rep==0)]
    for i,c in enumerate(cuts):
        end=cuts[i+1].start if i+1<len(cuts) else items[-1].end
        title=c.move.title
        if c.kind=='finish':title='Workout complete'
        elif cut!='demo' and c.move.slug=='lunge':title+=' | '+c.lead
        yield c.start,end,title
