"""Full-body sessions. One lens per rep, identical timing across all chapters."""
from dataclasses import dataclass,replace

@dataclass(frozen=True)
class Move:
    slug:str
    title:str
    kit:str
    cues:tuple[str,str]
    views:tuple[tuple[float,...],tuple[float,...]]

# start yaw, end yaw, elevation, frame height, target X, target Y in world,
# target height, vertical tracking and inward dolly.
curl=Move('curl','Hammer curl','Dumbbells',('Curl','Lower'),
          ((-23,-10,6,2.56,-.034,-.034,.937,.012,.04),
           (63,53,5,2.58,-.021,-.054,.915,.012,.08)))
squat=Move('squat','Front squat','Dumbbells',('Squat','Stand'),
          ((31,44,7,2.635,-.057,-.104,.939,.225,.208),
           (-88,-81,4.5,2.605,-.011,-.071,.925,.223,.187)))
split=Move('lunge','Split squat','Bodyweight',('Lower','Rise'),
          ((-54,-67,6,2.527,0,-.055,.881,.131,.124),
           (44,32,4.5,2.581,0,-.02,.856,.115,.126)))
row=Move('row','Bent-over row','Barbell',('Row','Extend'),
          ((57,67,12,2.501,-.011,-.090,.748,.018,.059),
           (-62,-54,5,2.563,.051,-.073,.736,.009,.048)))
press=Move('press','Shoulder press','Dumbbells',('Press','Lower'),
          ((-25,-12,6,3.047,-.057,-.080,1.123,-.024,.005),
           (43,52,4,3.116,-.052,-.081,1.118,-.03,.009)))
wide=Move('wide','Wide curl','Dumbbells',('Curl','Lower'),
          ((23,11,5,2.727,-.084,-.088,.916,.008,.081),
           (-53,-42,5,2.632,-.022,-.081,.917,.007,.063)))
arnold=Move('arnold','Arnold press','Dumbbells',('Rotate and press','Return'),
          ((21,9,5,3.085,-.055,-.062,1.090,-.034,.012),
           (-46,-56,6,3.094,-.052,-.073,1.099,-.022,.011)))
deadlift=Move('deadlift','Deadlift','Barbell',('Lift','Lower'),
          ((54,67,4,2.824,-.011,-.069,.929,.165,.176),
           (-69,-56,7,2.785,-.014,-.055,.927,.165,.163)))
rotation=Move('twist','Squat rotation','Bodyweight',('Rotate','Return'),
          ((15,-5,7,2.66,0.,-.028,.916,.104,.076),
           (-36,-51,5,2.64,0.,-.025,.928,.111,.082)))

programs={
    'mr-color':[curl,squat,row,split,press],
    'ms-color':[squat,wide,split,arnold,deadlift]
}
# Third and fourth angles alternate through the extended session. Both
# remain wide enough for all the equipment and the full eccentric return.
alternate={
  'curl': ((-107,-122,7,2.64,-.015,-.059,.94,.009,.059),
           (20,34,10,2.65,-.017,-.060,.926,.015,.079)),
  'squat': ((-36,-23,12,2.72,-.04,-.078,.954,.217,.158),
            (110,98,6,2.68,-.019,-.065,.939,.216,.143)),
  'lunge': ((-16,-28,8,2.668,-.022,-.056,.883,.132,.139),
            (82,92,6,2.627,.0,-.084,.889,.134,.092)),
  'row': ((-122,-108,13,2.561,-.045,-.080,.786,.013,.053),
          (46,59,3.5,2.76,-.006,-.081,.765,.018,.036)),
  'press': ((153,164,6,3.106,-.032,-.069,1.119,-.022,.005),
            (-74,-63,10,3.164,-.02,-.076,1.099,-.035,.021)),
  'wide': ((102,118,7,2.74,-.05,-.076,.918,.008,.048),
           (-20,-32,11,2.728,-.039,-.062,.922,.013,.057)),
  'arnold': ((-154,-166,4,3.12,-.03,-.061,1.097,-.019,.012),
             (72,61,9,3.105,-.036,-.064,1.088,-.018,.019)),
  'deadlift': ((-97,-84,4.5,2.66,-.026,-.051,.939,.209,.14),
               (44,57,11,2.923,-.025,-.062,.916,.148,.161))
}
def label_for(who):return 'Mr Color' if who=='mr-color' else 'Ms Color'
def slug_for(move,j):return 'switch' if move.slug=='lunge' and j%2 else move.slug
def track(who,move,j,t):
    from math import cos,pi
    start,end,elev,h,x,y,z,follow,push=move.views[j] if j<2 else alternate[move.slug][j-2]
    p=.5-.5*cos(t*pi)
    move_time=.5-.5*cos(t*2*pi)
    if move.slug=='deadlift':move_time=1.-move_time
    female=who=='ms-color'
    az=start+(end-start)*(.39*t+.61*p)
    if female:
        h*=.989 if move.slug not in ('press','arnold')else .977
        z-=.012
    return ((x,y,z-follow*move_time),az,elev,h-push*move_time-.024*(p-.5),87.)
