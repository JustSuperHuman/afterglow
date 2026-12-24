"""Shared cut list and framing for three identically lit joint comparisons."""
from dataclasses import dataclass
@dataclass(frozen=True)
class Shot:
    slug: str
    title: str
    side: str
    focus: str
    az: float
    elev: float
    span: float
    forward: float
    up: float
    follow: float

# Most of the frame is the arm or leg. Moderate projection keeps both adjoining
# segments visible. The camera makes the same move for all release candidates.
shots={
    'mr-color':[
        Shot('curl','Hammer curl','Left','ForeArm',71,7,.854,.072,.026,.086),
        Shot('wide','Wide curl','Right','ForeArm',-87,3,.767,.044,.039,.078),
        Shot('squat','Front squat','Left','Leg',82,3,.946,-.105,.009,0),
        Shot('lunge','Split squat','Right','Leg',-62,8,1.13,-.106,-.025,0)],
    'ms-color':[
        Shot('curl','Hammer curl','Right','ForeArm',-73,6,.815,.072,.026,.086),
        Shot('press','Shoulder press','Left','ForeArm',27,6,.863,.011,.006,.107),
        Shot('squat','Front squat','Left','Leg',79,2,.926,-.120,.015,0),
        Shot('lunge','Split squat','Left','Leg',72,5,1.085,-.096,.044,0)]
}
order=[('mr-color','curl'),('ms-color','curl'),('mr-color','squat'),('ms-color','squat'),
       ('mr-color','wide'),('ms-color','press'),('mr-color','lunge'),('ms-color','lunge')]

