"""Amapiano: low hips, loose knees and shoulders that answer the log drum."""
label, prefix = 'Amapiano', 'ama'
tempo, poster = 112, 'ama-legwork'
HOME = dict(stance=.17, open=16, bend=.12)
CARRY = dict(U=(.55, -.8, .15), F=(.15, -.1, 1))


def legwork(m):
    m.groove(bounce=.03, chest=3)
    m.chest(0, pitch=12)
    for i in range(4):
        out = i % 2 == 0
        m.knee('B', i + .5, 40, 'soft', .4).knee('B', i + 1, -22, 'soft', .4)
        m.swivel('L', i + .5, 34, 'ball', .4, 'soft').swivel('R', i + .5, 34, 'ball', .4, 'soft').swivel('L', i + 1, -8, 'ball', .4, 'soft').swivel('R', i + 1, -8, 'ball', .4, 'soft')
        m.heel('B', i + .75, 14, 'soft', .25).heel('B', i + 1, 0, 'soft', .22)
        s, o = ('L', 'R') if out else ('R', 'L')
        m.arm(s, i + 1, U=(.75, -.5, .4), F=(.1, .5, .85), ease='soft', dur=.6).arm(o, i + 1, U=(.65, -.75, -.1), F=(.4, -.7, .5), ease='soft', dur=.6)
        m.chest(i + 1, 'soft', .6, yaw=9 if out else -9, roll=5 if out else -5).weight(i + 1, .4 if out else -.4)
    m.head(1, 'soft', .6, yaw=8).head(3, 'soft', .6, yaw=-8).hand('B', 0, 'cup').mirrored()


def cat(m):
    m.lateral = .65
    m.groove(bounce=.02)
    m.heel('B', 0, 30).bend(0, .1).chest(0, pitch=14)
    for i in range(8):
        s, o, k = ('L', 'R', 1) if i % 2 == 0 else ('R', 'L', -1)
        m.air(s, i + .6, .1, .15, .16, 6, pitch=30, dur=.45, w=.6).step(s, i + 1, .08, .1, 6, dur=.36, lift=0, w=.6, heel=30).slide(o, i + 1.0, .09, -.07, 8, dur=.6, heel=32)
        m.reach(s, i + 1, (.16, 1.42, .34), elbow=(1, -.5, -.1), H=(.05, -.85, .5), P=(0, -.5, -.85), ease='soft', dur=.6).reach(o, i + 1, (.17, 1.2, .24), elbow=(1, -.4, -.3), H=(0, -.4, .9), P=(0, -.9, -.4), ease='soft', dur=.6)
        m.chest(i + 1, 'soft', .6, yaw=-8 * k, roll=6 * k).head(i + 1, 'soft', .6, yaw=10 * k, pitch=2).shrug(i + 1, **{s: 9, o: 0}, ease='soft', dur=.6)
    m.hand('B', 0, 'claw')


def log_drum(m):
    m.step('L', 0, .32, .04, 30, w=0).step('R', 0, .32, .04, 30, w=None).bend(0, .32, 'fall', .3).chest(0, 'bang', .28, pitch=26, pop=-.4).head(0, 'bang', .28, pitch=10)
    m.arm('B', 0, U=(.8, -.45, .3), F=(.1, -.85, .5), ease='bang').hand('B', 0, 'fist').shrug(0, 0)
    for i, (t, k) in enumerate(((.75, 1), (1.5, -1), (2, 1), (2.75, -1), (3.5, 1))):
        s, o = ('L', 'R') if k > 0 else ('R', 'L')
        m.shrug(t, **{s: 16, o: -3}, ease='hit', dur=.25).chest(t, 'hit', .3, roll=-9 * k, yaw=12 * k).bend(t, .27, 'hit', .25).bend(t + .3, .32, 'soft', .25).weight(t, .5 * k, 'hit', .3)
        m.arm(s, t, U=(.85, -.2, .35), F=(.2, -.7, .7), ease='hit', dur=.3).arm(o, t, U=(.7, -.65, .1), F=(.2, -.85, .4), ease='hit', dur=.3).head(t, 'hit', .3, yaw=12 * k, pitch=4)
    m.bend(4, .12, 'rise', .4).chest(4, 'hit', pitch=6, roll=0, yaw=0, pop=.7).arm('B', 4, U=(.85, .3, .25), F=(.3, .9, .3), ease='hit').shrug(4, 0).head(4, 'hit', pitch=-8, yaw=0).weight(4, 0)
    for i in range(3):
        s, o, k = ('L', 'R', 1) if i % 2 == 0 else ('R', 'L', -1)
        m.air(s, 4.6 + i, .2, .2, .16, 20, pitch=16, dur=.45, w=.6).step(s, 5 + i, .22 + .03 * i, .02, 24, dur=.35, lift=0, w=.4, ease='fall').bend(5 + i, .15 + .04 * i, 'fall', .3)
        m.arm(s, 5 + i, U=(.8, -.4, .4), F=(.2, .2, .95), ease='soft', dur=.5).arm(o, 5 + i, U=(.75, .1, .4), F=(.15, .8, .6), ease='soft', dur=.5).chest(5 + i, 'soft', .5, yaw=9 * k, pitch=14)
    m.hand('B', 4, 'cup')


def gwara(m):
    m.groove(bounce=.025)
    m.weight(0, -.85, 'soft', .5).bend(0, .1)
    # One loose leg draws circles from the hip while the same arm swings with it.
    for t in (0, 1, 2):
        m.air('L', t + .3, .28, .14, .1, 26, pitch=14, dur=.35, w=None).air('L', t + .65, .2, .2, .22, -4, pitch=8, dur=.35, w=None).air('L', t + 1, .06, .12, .1, 0, pitch=16, dur=.35, w=None)
        m.knee('L', t + .3, 34, 'soft', .35).knee('L', t + 1, -24, 'soft', .4)
        m.arm('L', t + .3, U=(.9, -.15, .2), F=(.5, -.6, .6), H=(.4, -.9, .3), ease='flow').arm('L', t + .65, U=(.7, .1, .6), F=(-.1, -.3, 1), H=(-.2, -.8, .6), ease='flow').arm('L', t + 1, U=(.45, -.6, .6), F=(-.6, -.4, .7), H=(-.5, -.8, .3), ease='flow')
        m.hips(t + .3, 'soft', .35, roll=6, yaw=8).hips(t + 1, 'soft', .4, roll=-3, yaw=-8).chest(t + .3, 'soft', .35, roll=-8).chest(t + 1, 'soft', .4, roll=3)
    m.arm('R', 0, **CARRY, ease='soft').arm('R', 2, U=(.7, -.6, .3), F=(.3, .3, .9), ease='soft', dur=1).step('L', 3.7, .17, 0, 16, dur=.4, lift=0, w=.3).knee('L', 3.7, 6, 'soft', .3).knee('L', 4, 6, 'soft', .1).weight(4, .85, 'soft', .3).head(1, yaw=12, pitch=6).head(3, yaw=0).chest(0, pitch=8).hand('B', 0, 'cup').mirrored()


def zanku(m):
    m.lateral = .65
    m.groove(bounce=.02)
    m.chest(0, pitch=10)
    m.air('L', .5, .12, .22, .1, 10, pitch=16, dur=.4, w=.7).step('L', 1, .16, .1, 16, dur=.3, lift=0, w=.4, ease='fall').bend(1, .18, 'fall', .3).bend(1.5, .1)
    m.step('L', 1.6, .14, 0, 14, dur=.4, w=.6).air('R', 2, .12, .2, .4, 8, pitch=-14, dur=.45, ease='whip', w=.7).step('R', 2.6, .16, -.04, 18, dur=.4, lift=0, w=.7)
    m.air('L', 3, .16, .32, .3, 14, pitch=10, dur=.4, ease='whip', w=.8).step('L', 3.5, .26, .04, 26, dur=.34, lift=0, w=.3, ease='fall').bend(3.5, .2, 'fall', .3).step('L', 4, .17, 0, 16, dur=.3, w=0, lift=.03).bend(4, .12)
    m.arm('B', 0, **CARRY, ease='soft').arm('L', 1, U=(.75, -.6, .1), F=(.4, -.7, .55), ease='hit').arm('R', 1, U=(.7, -.2, .55), F=(0, .6, .8), ease='hit').arm('L', 2, U=(.8, .1, .35), F=(.3, .7, .6), ease='hit').arm('R', 2, U=(.6, -.75, -.2), F=(.35, -.75, .4), ease='hit')
    m.arm('B', 3, U=(.75, .1, .45), F=(-.1, .7, .7), ease='hit').arm('B', 3.5, U=(.8, -.5, .2), F=(.45, -.75, .4), ease='bang').chest(2, yaw=-10).chest(3, 'soft', yaw=8, pitch=0).chest(3.5, 'bang', .25, yaw=0, pitch=20).chest(4, pitch=10).head(2, yaw=-8).head(3.5, yaw=0, pitch=8).hand('B', 0, 'cup').mirrored()


def shoulders(m):
    m.groove(bounce=.022, rate=2)
    m.bend(0, .14).chest(0, pitch=16)
    for i in range(16):
        k = 1 if i % 2 else -1
        size = 1 if i % 8 < 6 else .4
        m.shrug(i / 2, L=13 * size if k > 0 else 0, R=0 if k > 0 else 13 * size, ease='soft', dur=.36).chest(i / 2, 'soft', .36, yaw=10 * k * size, side=.25 * k * size)
    for t, k in ((0, -1), (4, 1)):
        lead, other = ('L', 'R') if k > 0 else ('R', 'L')
        m.weight(t + 1, .55 * k, 'soft', 1).head(t + 1, 'soft', .8, yaw=16 * k, roll=6 * k).arm(lead, t + 1, U=(.9, -.05, .25), F=(.75, -.1, .6), P=(0, 1, 0), ease='soft', dur=1).arm(other, t + 1, U=(.55, -.75, .3), F=(-.3, .1, .95), ease='soft', dur=1).bend(t + 2, .24, 'soft', 1).bend(t + 4, .14, 'soft', 1)
    m.hand('B', 0, 'cup')


def hands_up(m):
    m.groove(bounce=.035, chest=3)
    for i in range(8):
        s, o, k = ('L', 'R', 1) if i % 2 == 0 else ('R', 'L', -1)
        rise = min(1, i / 5)
        m.arm('B', i + .5, U=(.65, -.1 + .7 * rise, .45), F=(.1, .75, .45), H=(0, .2, 1), P=(0, -1, 0), ease='soft', dur=.45).arm('B', i + 1, U=(.55, .1 + .85 * rise, .35), F=(.05, .95, .2), H=(0, 1, .1), P=(0, 0, 1), ease='soft', dur=.45)
        m.step(s, i + 1, .19, .02, 18, lift=.05, dur=.45, w=.45).chest(i + 1, 'soft', .5, roll=5 * k).head(i + 1, 'soft', .5, pitch=-10 * rise, roll=-4 * k)
    m.bend(0, .14, 'flow').bend(6, .07, 'flow').hand('B', 0, 'flat')


def sway(m):
    m.groove(bounce=.016)
    for t, k in ((1, 1), (3, -1), (5, 1), (7, -1)):
        s, o = ('L', 'R') if k > 0 else ('R', 'L')
        m.weight(t, .65 * k, 'flow').hips(t, 'flow', roll=-8 * k, yaw=5 * k).chest(t, 'flow', roll=7 * k, yaw=-4 * k, pitch=6).head(t + .2, 'flow', roll=6 * k, yaw=6 * k).knee(s, t, 16, 'flow').knee(o, t, -8, 'flow').heel(o, t, 14, 'soft', 1).heel(s, t, 0, 'soft', 1)
        m.arm(s, t, U=(.6, -.7, .3), F=(.1, .1, 1), ease='flow').arm(o, t, U=(.55, -.8, .1), F=(.2, -.45, .85), ease='flow')
    m.hand('B', 0, 'cup')


moves = [
    dict(id='ama-legwork', label='Legwork', counts=8, energy=.75, family='footwork', roles='groove drive', mirrored=True, dance=legwork, home=HOME),
    dict(id='ama-cat', label='Pouncing cat', counts=8, energy=.7, family='footwork', roles='groove answer rise', dance=cat, home=dict(HOME, facing=22)),
    dict(id='ama-log', label='Log drum drop', counts=8, energy=.95, family='hits', roles='impact drive', dance=log_drum, home=HOME),
    dict(id='ama-gwara', label='Gwara gwara', counts=8, energy=.75, family='footwork', roles='drive answer', mirrored=True, dance=gwara, home=HOME),
    dict(id='ama-zanku', label='Zanku stomp', counts=8, energy=.85, family='footwork', roles='drive', mirrored=True, dance=zanku, home=HOME),
    dict(id='ama-shoulders', label='Shoulder talk', counts=8, energy=.7, family='hits', roles='surge answer lift suspense', dance=shoulders, home=HOME),
    dict(id='ama-hands', label='Hands to the sky', counts=8, energy=.7, family='reach', roles='lift rise surge', dance=hands_up, home=HOME),
    dict(id='ama-sway', label='Sunset sway', counts=8, energy=.35, family='flow', roles='calm release', dance=sway, home=HOME),
    dict(id='ama-groove', label='Late-night groove', chain='legwork cat gwara shoulders zanku legwork log hands', energy=.75, family='footwork', roles='groove drive'),
]
