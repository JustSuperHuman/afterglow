"""Jumpstyle and shuffle: hard kicks, running man, T-steps and spins off the floor."""
label, prefix = 'Jumpstyle', 'jump'
tempo, poster = 145, 'jump-running-man'
HOME = dict(stance=.1, open=8, bend=.06, facing=24)
SWING = lambda m, s, t: m.arm(s, t, U=(.5, -.75, .45), F=(.1, .2, 1), ease='soft', dur=.5).arm('R' if s == 'L' else 'L', t, U=(.5, -.75, -.45), F=(.35, -.6, .5), ease='soft', dur=.5)


def hop(m, support, t, height=.05, **to):
    """The standing foot leaves the floor and comes down on the count."""
    m.step(support, t, lift=height, dur=.42, w=.7, heel=10, **to).heel(support, t + .3, 4, 'soft', .25)
    m.bend(t - .3, .02, 'soft', .25).bend(t + .02, .075, 'soft', .25)


def kicks(m):
    m.lateral = .6
    m.chest(0, pitch=6)
    # Kick, kick, cross and back: the classic five.
    hop(m, 'R', 1); m.air('L', 1, .1, .4, .5, 4, pitch=22, dur=.55, ease='whip', w=.8)
    hop(m, 'R', 2); m.air('L', 1.5, .1, .16, .02, 6, pitch=26, dur=.4, w=None).air('L', 2, .08, .46, .54, 4, pitch=26, dur=.45, ease='whip', w=.8)
    m.step('L', 3, .09, .02, 8, dur=.5, lift=0, w=.8, heel=8).air('R', 3, .1, .2, -.28, 8, pitch=44, dur=.55, ease='whip', w=.8)
    m.step('R', 4, .1, 0, 8, dur=.5, lift=0, w=.7, heel=8).air('L', 4, .1, .22, -.26, 8, pitch=44, dur=.5, ease='whip', w=.8).bend(3.02, .075).bend(3.6, .02).bend(4.02, .075)
    for t, s in ((1, 'R'), (2, 'R'), (3, 'L'), (4, 'R')):
        SWING(m, s, t)
        m.chest(t, 'soft', .5, yaw=(-9 if s == 'R' else 9))
    m.hand('B', 0, 'fist').mirrored()


def running_man(m):
    m.lateral = .5
    m.chest(0, pitch=10)
    for i in range(8):
        s, o, k = ('L', 'R', 1) if i % 2 == 0 else ('R', 'L', -1)
        t = i + 1
        # The knee comes up on the and, lands in front, and the other foot slides back under.
        m.air(s, t - .45, .1, .3, .2, 6, pitch=20, dur=.45, w=.6).step(s, t, .1, .2, 6, dur=.38, lift=0, w=.15, heel=0)
        m.slide(o, t, .1, -.2, 14, dur=.42).heel(o, t, 16, 'soft', .3)
        m.bend(t - .45, .03, 'soft', .4).bend(t, .1, 'soft', .4)
        SWING(m, o, t)
        m.chest(t, 'soft', .45, yaw=-8 * k)
    m.hand('B', 0, 'fist').head(0, pitch=4)


def t_step(m):
    m.lateral = .75
    m.chest(0, pitch=5)
    for i in range(4):
        u = .06 + .065 * i
        out, inn = i % 2 == 0, i % 2 == 1
        m.swivel('R', i + 1, 34 if out else -12, 'ball' if out else 'heel', dur=.45, ease='soft')
        if out:
            m.air('L', i + 1, .2, .26, .02, 34, pitch=12, dur=.5, w=.8).knee('L', i + 1, 30, 'soft', .4)
        else:
            m.step('L', i + 1, .08, .0, -6, dur=.42, lift=0, w=.2, heel=20).knee('L', i + 1, -8, 'soft', .4)
        m.bend(i + 1, .04 if out else .1, 'soft', .4)
        m.arm('L', i + 1, U=(.85, .1 if out else -.4, .3), F=(.7, .3 if out else -.2, .5), P=(0, -1, 0), ease='soft', dur=.5).arm('R', i + 1, U=(.75, -.5 if out else .05, .3), F=(.4, -.2 if out else .3, .7), P=(0, -1, 0), ease='soft', dur=.5)
        m.chest(i + 1, 'soft', .5, roll=6 if out else -4)
    m.step('L', 4, .1, 0, 8, dur=.4, lift=0, w=0, heel=6).knee('L', 4, 6).swivel('R', 4, 8, 'heel', dur=.4, ease='soft').hand('B', 0, 'soft').mirrored()


def side_kicks(m):
    m.lateral = .7
    hop(m, 'R', 1); m.air('L', 1, .46, .34, .04, 20, pitch=30, dur=.55, ease='whip', w=.85).arm('L', 1, U=(.85, -.35, .1), F=(.8, -.3, .3), ease='whip').arm('R', 1, U=(.75, .2, .3), F=(-.1, .8, .5), ease='whip').chest(1, 'whip', roll=-12).head(1, yaw=14)
    m.step('L', 2, -.05, .1, 6, dur=.5, lift=0, w=.7, heel=8).air('R', 2, .12, .16, -.2, 8, pitch=40, dur=.5, w=.8).chest(2, 'soft', roll=0, yaw=8).bend(2.02, .08).arm('B', 2, U=(.6, -.7, .2), F=(-.1, .1, 1), ease='soft')
    m.step('R', 3, .12, -.02, 8, dur=.5, lift=0, w=.7, heel=8).air('L', 3, .12, .34, .4, 4, pitch=16, dur=.55, ease='whip', w=.8).bend(3.02, .08).chest(3, 'soft', yaw=-10)
    m.step('L', 4, .1, 0, 8, dur=.45, lift=0, w=0, heel=6).chest(4, yaw=0).head(3, yaw=0).hand('B', 0, 'fist')
    SWING(m, 'R', 3)
    m.mirrored()


def spin_jump(m):
    m.lateral = .7
    m.bend(0, .2, 'fall', .3).step('L', 0, .24, .08, 24).step('R', 0, .24, -.08, 24).chest(0, 'bang', .3, pitch=14).arm('L', 0, U=(.75, -.5, .4), F=(.2, .1, 1), ease='bang').arm('R', 0, U=(.8, -.45, -.3), F=(.6, -.6, .2), ease='bang').head(0, pitch=2)
    m.jump(1.4, 2.6, .24, .1).turn(1.3, 2.7, 360, None, 'soft').arm('B', 1.9, U=(.4, -.75, .55), F=(-.8, .3, .5), ease='soft', dur=.5).arm('B', 2.8, U=(.85, -.3, .2), F=(.7, -.1, .5), ease='soft', dur=.6).chest(1.9, pitch=0).chest(2.9, pitch=10)
    m.step('L', 2.6, .16, .04, 16, dur=.5, lift=.06, w=0).step('R', 2.6, .16, -.02, 16, dur=.5, lift=.06, w=0)
    hop(m, 'R', 4); m.air('L', 4, .08, .5, .54, 4, pitch=28, dur=.55, ease='whip', w=.8); SWING(m, 'R', 4)
    m.step('L', 5, .1, .02, 8, dur=.5, lift=0, w=.8, heel=8).air('R', 5, .08, .5, .54, 4, pitch=28, dur=.55, ease='whip', w=.8).bend(5.02, .08); SWING(m, 'L', 5)
    m.step('R', 6, .1, -.02, 8, dur=.5, lift=0, w=.7, heel=8).air('L', 6, .1, .24, -.28, 8, pitch=44, dur=.5, w=.8).bend(6.02, .08); SWING(m, 'R', 6)
    m.step('L', 6.9, .12, .02, 12, dur=.4, lift=0, w=0).bend(7, .04).chest(5, pitch=4).jump(7.2, 7.95, .1, .05).hand('B', 0, 'fist')


def charleston(m):
    m.lateral = .55
    for i in range(2):
        t = i * 4
        m.step('L', t + 1, .1, .06, 14, dur=.42, w=.7, heel=8).air('R', t + 2, .09, .36, .48, 6, pitch=24, dur=.6, ease='whip', w=.8).step('R', t + 3, .1, -.06, 14, dur=.5, lift=0, w=.7, heel=8).air('L', t + 4, .1, .2, -.36, 10, pitch=46, dur=.6, ease='whip', w=.8)
        for j, (lead, twist) in enumerate((('R', 16), ('L', -16), ('R', 16), ('L', -16))):
            SWING(m, lead, t + j + 1)
            m.bend(t + j + .5, .03, 'soft', .4).bend(t + j + 1, .085, 'soft', .4)
        m.chest(t + 2, pitch=-3).chest(t + 4, pitch=14)
        for j in range(4):
            foot = 'L' if j < 2 else 'R'
            m.heel(foot, t + j + 1.5, 16, 'soft', .3).heel(foot, t + j + 2, 0, 'soft', .3)
    m.hand('B', 0, 'soft')


def high_knees(m):
    m.lateral = .55
    m.chest(0, pitch=-3)
    for i in range(16):
        s, o, k = ('L', 'R', 1) if i % 2 == 0 else ('R', 'L', -1)
        t = i / 2
        lift = .26 + .012 * i
        m.air(s, t + .25, .1, lift, .2, 6, pitch=24, dur=.25, w=.5).step(s, t + .5, .1, .02, 8, dur=.25, lift=0, w=.4, heel=12, ease='fall')
        m.arm(o, t + .25, U=(.45, -.75 + .03 * i, .55), F=(.05, .75, .6), ease='soft', dur=.4).arm(s, t + .25, U=(.5, -.8, -.4), F=(.3, -.3, .7), ease='soft', dur=.4).chest(t + .25, 'soft', .4, yaw=7 * k)
    m.groove(bounce=.025, rate=2).hand('B', 0, 'fist')


def march(m):
    m.lateral = .6
    m.groove(bounce=.025)
    for i in range(8):
        s, o, k = ('L', 'R', 1) if i % 2 == 0 else ('R', 'L', -1)
        m.step(s, i + 1 if i < 7 else 8, .1, .24 if i < 7 else 0, 10, dur=.45, w=None, lift=.05).dig(s, i + 1, 24 if i < 7 else 0, 'soft', .3)
        if i < 7:
            m.step(s, i + 1.6, .1, 0, 8, dur=.4, w=.4, lift=.03).dig(s, i + 1.6, 0, 'soft', .3)
        m.weight(i + 1, -.6 * k)
        rise = i / 7
        m.arm('B', i + 1, U=(.6, -.8 + 1.1 * rise, .45), F=(.1, .2 + .8 * rise, 1 - .8 * rise), ease='hit', dur=.35).arm('B', i + 1.5, U=(.65, -.85 + .9 * rise, .3), F=(.2, -.1 + .7 * rise, 1 - .5 * rise), ease='soft', dur=.4)
        m.head(i + 1, 'hit', pitch=8 - 14 * rise)
    m.hand('B', 0, 'fist')


def easy(m):
    m.groove(bounce=.02)
    for i, (s, o, k) in enumerate((('L', 'R', 1), ('R', 'L', -1)) * 2):
        t = i * 2
        m.step(s, t + 1, .17, .02, 12, w=.6).tap(o, t + 2, .02, .02, 10, heel=24)
        m.arm(s, t + 1, U=(.55, -.8, .1), F=(.25, -.55, .75), ease='flow').arm(o, t + 1, U=(.45, -.85, .2), F=(-.1, -.2, 1), ease='flow').chest(t + 1, 'flow', yaw=8 * k, roll=3 * k).head(t + 1, 'flow', yaw=8 * k)
    m.hand('B', 0, 'soft')


moves = [
    dict(id='jump-kicks', label='Double kick', counts=8, energy=.95, family='footwork', roles='drive', mirrored=True, dance=kicks, home=HOME),
    dict(id='jump-running-man', label='Hard running man', counts=8, energy=.9, family='footwork', roles='drive groove', dance=running_man, home=dict(HOME, facing=38)),
    dict(id='jump-t-step', label='T-step', counts=8, energy=.8, family='footwork', roles='groove answer', mirrored=True, dance=t_step, home=dict(HOME, facing=0)),
    dict(id='jump-side', label='Side kick hop', counts=8, energy=.9, family='footwork', roles='answer drive', mirrored=True, dance=side_kicks, home=dict(HOME, facing=0)),
    dict(id='jump-spin', label='Spin jump', counts=8, energy=1, family='turn', roles='impact', dance=spin_jump, home=dict(HOME, facing=0)),
    dict(id='jump-charleston', label='Rave Charleston', counts=8, energy=.75, family='footwork', roles='groove drive answer', dance=charleston, home=dict(HOME, facing=34)),
    dict(id='jump-knees', label='High knees', counts=8, energy=.95, family='footwork', roles='surge lift', dance=high_knees, home=HOME),
    dict(id='jump-march', label='Heel march', counts=8, energy=.6, family='footwork', roles='rise lift groove suspense', dance=march, home=dict(HOME, facing=0)),
    dict(id='jump-easy', label='Warm-down', counts=8, energy=.35, family='flow', roles='calm release', dance=easy, home=dict(HOME, facing=0)),
    dict(id='jump-hardcourt', label='Hard court', chain='running-man t-step kicks charleston side spin -kicks running-man', energy=.95, family='footwork', roles='groove drive'),
]
