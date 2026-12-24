"""Krump: stomps, jabs, chest pops and arm swings, all from a low wide base."""
label, prefix = 'Krump', 'krump'
tempo, poster = 98, 'krump-stomp'
BASE = dict(stance=.27, open=24, bend=.13)
GUARD = dict(U=(.6, -.75, .15), F=(.05, .15, 1))


def stomp(m):
    m.groove(bounce=.025, chest=4)
    m.arm('B', 0, U=(.75, -.6, -.1), F=(.35, -.5, .75), ease='hit').chest(0, 'hit', pitch=16, pop=-.5).head(0, 'hit', pitch=8)
    m.air('L', 1.5, .24, .34, .12, 20, pitch=10, dur=.55, w=.7).arm('B', 1.5, U=(.7, .1, .3), F=(.1, .9, .35), ease='rise', dur=.6).chest(1.5, 'rise', .6, pitch=-6, pop=.3)
    m.step('L', 2, .3, .06, 26, dur=.3, lift=0, w=.35, ease='fall').bend(2, .2, 'fall', .3).bend(2.7, .13, 'rise', .5)
    m.arm('B', 2, U=(.72, -.65, .05), F=(.3, -.75, .55), ease='bang', dur=.22).chest(2, 'bang', .25, pitch=20, pop=-.6).head(2, 'bang', .25, pitch=12)
    m.chest(3, 'hit', .25, pop=1.1, pitch=2).arm('B', 3, U=(.8, -.5, -.35), F=(.35, -.75, .35), ease='hit', dur=.25).head(3, 'hit', .25, pitch=-12).chest(3.5, 'hit', .25, pop=-.3)
    m.step('L', 4, .27, 0, 24, dur=.4, w=0).hand('B', 0, 'fist').mirrored()


def jabs(m):
    m.groove(bounce=.03, chest=3)
    m.arm('B', 0, **GUARD, ease='hit').chest(0, 'hit', pitch=14, yaw=0)
    m.arm('L', 1, U=(.1, -.05, 1), F=(-.08, .02, 1), P=(0, -1, 0), ease='bang', dur=.22).chest(1, 'snap', .45, yaw=-26, pop=.4).hips(1, 'bang', .25, yaw=-10).arm('L', 1.5, **GUARD, ease='rise', dur=.35)
    m.arm('R', 2, U=(.1, .0, 1), F=(-.1, .1, 1), P=(0, -1, 0), ease='bang', dur=.22).chest(2, 'snap', .5, yaw=30, pop=.6).hips(2, 'bang', .25, yaw=12).arm('R', 2.5, **GUARD, ease='rise', dur=.35)
    m.step('R', 2, .3, .12, 20, dur=.35, w=.4).bend(2, .17, 'hit').bend(3, .13)
    m.arm('L', 3, U=(.9, .25, .3), F=(-.55, .75, .35), ease='bang', dur=.24).chest(3, 'bang', .25, yaw=-18, roll=-8, pop=0).head(3, 'hit', .3, yaw=-8, roll=-6)
    m.arm('L', 3.5, U=(.8, -.55, .2), F=(.6, -.7, .4), ease='bang', dur=.25).chest(3.5, 'bang', .25, yaw=8, roll=4, pitch=22)
    m.arm('B', 4, **GUARD, ease='rise', dur=.35).chest(4, 'hit', yaw=0, roll=0, pitch=14).hips(4, 'hit', yaw=0).head(4, 'hit', yaw=0, roll=0).step('R', 4, .27, 0, 24, dur=.4, w=0)
    m.hand('B', 0, 'fist').mirrored()


def chest_pops(m):
    m.groove(bounce=.02)
    m.arm('B', 0, U=(.75, -.6, -.35), F=(.5, -.7, .3), ease='soft')
    for t, size in ((0, 1.1), (1, 1.1), (2, .9), (2.5, .9), (3, 1.25)):
        m.chest(t, 'hit', .2, pop=size, pitch=-4 * size).head(t, 'hit', .25, pitch=-9 * size).shrug(t, 5, ease='hit', dur=.2)
        m.arm('B', t, U=(.72, -.55, -.5), F=(.45, -.75, .2), ease='hit', dur=.2)
        m.chest(t + .42 if t != 3 else 3.7, 'soft', .22, pop=-.55, pitch=12).head(t + .45 if t != 3 else 3.7, 'soft', .25, pitch=6).shrug(t + .42, 0, ease='soft', dur=.2)
        m.arm('B', t + .45 if t != 3 else 3.7, U=(.8, -.55, .05), F=(.3, -.6, .7), ease='soft', dur=.25)
    m.weight(0, -.35).weight(2, .35).hips(1, x=-.03, yaw=-8).hips(3, x=.03, yaw=8).hand('B', 0, 'claw').mirrored()


def arm_swing(m):
    m.groove(bounce=.02)
    m.bend(0, .3, 'fall', .3).chest(0, 'bang', .3, pitch=34, yaw=-14, pop=-.4).head(0, 'bang', .3, pitch=14).step('L', 0, .36, .1, 26)
    m.arm('L', 0, U=(.55, -.8, .3), F=(.2, -.95, .25), ease='bang').arm('R', 0, U=(.8, -.3, -.55), F=(.8, -.2, -.5), ease='bang')
    m.bend(1, .14, 'rise', .7).chest(1, 'soft', .6, pitch=10, yaw=10, pop=.2).head(1, 'soft', pitch=-4)
    m.arm('L', 1, U=(.85, -.1, .45), F=(.5, .65, .55), ease='flow').arm('L', 1.4, U=(.7, .75, .05), F=(.35, .9, -.2), ease='flow').arm('R', 1.5, U=(.75, -.6, .2), F=(.4, .1, .9), ease='soft')
    m.chest(1.6, 'soft', .4, pitch=-10, yaw=22, pop=.6).air('L', 1.6, .3, .2, .06, 24, pitch=14, dur=.4, w=.6)
    m.step('L', 2, .36, .12, 26, dur=.35, lift=0, w=.4, ease='fall').bend(2, .28, 'fall', .3).chest(2, 'snap', .4, pitch=30, yaw=-18, pop=-.4).head(2, 'bang', .3, pitch=12)
    m.arm('L', 2, U=(.5, -.6, .65), F=(.25, -.85, .5), ease='snap', dur=.55).arm('R', 2, U=(.8, -.35, -.5), F=(.7, -.45, -.4), ease='bang', dur=.3)
    m.chest(3, 'hit', .3, pitch=4, yaw=0, pop=.9).bend(3, .15, 'hit').arm('B', 3, U=(.85, -.15, -.3), F=(.6, .45, .5), ease='hit', dur=.3).head(3, 'hit', .3, pitch=-10)
    m.step('L', 4, .27, 0, 24, dur=.4, w=0).hand('B', 0, 'fist').mirrored()


def buck(m):
    m.groove(bounce=.02, rate=2, chest=4)
    m.chest(0, pitch=16).bend(0, .17)
    for i in range(8):
        s = 'LR'[i % 2]
        k = 1 if s == 'L' else -1
        m.air(s, i / 2 + .22, .27, .15, .02, 24, pitch=12, dur=.24, w=.35).step(s, i / 2 + .5, .27, 0, 24, dur=.24, lift=0, w=.35, ease='fall')
        m.chest(i / 2 + .5, 'hit', .2, yaw=-13 * k, pop=.5 if i % 2 else -.2)
        m.shrug(i / 2 + .5, **{s: 11, 'RL'[i % 2]: 0}, ease='hit', dur=.2)
        up = .15 + .1 * i
        m.arm(s, i / 2 + .5, U=(.8, min(.5, up - .4), .45), F=(.15, .75, .65), ease='hit', dur=.25).arm('RL'[i % 2], i / 2 + .5, U=(.75, -.6, .1), F=(.3, .1, .95), ease='hit', dur=.25)
    m.hand('B', 0, 'claw').head(0, pitch=4).head(2, pitch=-6).mirrored()


def prowl(m):
    m.groove(bounce=.022)
    m.bend(0, .24, 'flow').chest(0, 'flow', pitch=26)
    m.weight(0, -.8, 'flow').weight(2, .8, 'flow').weight(4, -.8, 'flow').weight(6, .8, 'flow')
    for t, k in ((1, -1), (3, 1), (5, -1), (7, 1)):
        m.chest(t, 'flow', roll=10 * k, yaw=16 * k).head(t + .3, 'flow', yaw=14 * k, roll=6 * k).shrug(t, **{'L' if k > 0 else 'R': 12, 'R' if k > 0 else 'L': 0}, ease='flow').hips(t, 'flow', yaw=6 * k)
        lead, other = ('L', 'R') if k > 0 else ('R', 'L')
        m.arm(lead, t, U=(.75, -.45, .5), F=(.05, .1, 1), ease='flow').arm(other, t, U=(.8, -.6, -.1), F=(.45, -.65, .6), ease='flow')
    m.chest(3.5, 'hit', .25, pop=.9).chest(4, 'soft', pop=0).chest(7.5, 'hit', .25, pop=.9).chest(8, 'soft', pop=0).hand('B', 0, 'claw')


def kill_off(m):
    m.bend(0, .24, 'fall', .3).step('L', 0, .4, .1, 28).step('R', 0, .38, -.05, 28).chest(0, 'bang', .3, pitch=-14, pop=1.2).head(0, 'bang', .3, pitch=-24)
    m.arm('B', 0, U=(.85, .1, -.3), F=(.75, .6, .1), P=(0, .2, 1), ease='bang').hand('B', 0, 'claw')
    m.chest(.9, 'hit', .2, pop=.6).chest(1.15, 'hit', .15, pop=1.2).chest(1.4, 'hit', .15, pop=.7).chest(1.65, 'hit', .15, pop=1.2)
    m.bend(2.5, .3, 'fall', .5).chest(2.5, 'soft', .7, pitch=36, pop=-.8).head(2.5, 'soft', .7, pitch=18).arm('B', 2.5, U=(.55, -.8, .35), F=(-.35, -.4, .85), ease='soft', dur=.8)
    m.jump(3.3, 4, .16, .06).arm('B', 3.6, U=(.7, .7, .1), F=(.3, .95, .05), ease='rise', dur=.5).chest(3.6, 'rise', .5, pitch=-8, pop=.6).head(3.6, 'rise', .5, pitch=-10)
    m.bend(4, .16).bend(4.3, .3, 'fall', .25).arm('B', 4.05, U=(.65, -.7, .25), F=(.4, -.85, .3), ease='bang', dur=.35).chest(4.15, 'bang', .35, pitch=34, pop=-.6).head(4.2, 'bang', .35, pitch=14)
    m.bend(5.2, .16, 'rise', .7).chest(5.2, 'soft', .7, pitch=14, pop=0).head(5.2, pitch=0)
    for i, (s, yaw) in enumerate((('L', -26), ('R', 26), ('L', -26))):
        m.arm(s, 5.5 + i * .5, U=(.1, 0, 1), F=(-.08, .05, 1), P=(0, -1, 0), ease='bang', dur=.2).arm(s, 5.95 + i * .5, **GUARD, ease='rise', dur=.3).chest(5.5 + i * .5, 'snap', .45, yaw=yaw)
    m.arm('B', 5.2, **GUARD, ease='soft').hand('B', 4, 'fist').hand('B', 7.6, 'claw').chest(7.2, yaw=0).bend(8, .24, 'fall', .3)


def rumble(m):
    """Drums with the feet and winds the ribs up; everything stays close enough to go twice as fast."""
    m.groove(bounce=.015, chest=3)
    for i in range(8):
        t, up = i + 1, i / 6 if i < 7 else 0
        s, o, k = ('L', 'R', 1) if i % 2 == 0 else ('R', 'L', -1)
        m.step(s, t, .27, .05 * (1 - up), 24, lift=.08, dur=.48, w=.3)
        m.chest(t, 'snap', .5, pitch=20 - 14 * up, yaw=9 * k, roll=-5 * k, pop=-.4 + 1.3 * up).head(t, 'snap', .5, pitch=10 - 16 * up, yaw=-5 * k)
        m.arm(s, t, U=(.7, -.62 + .4 * up, .22), F=(-.1, .2 + .3 * up, 1), ease='snap', dur=.5).arm(o, t, U=(.72, -.68 + .4 * up, -.12), F=(.08, -.02 + .3 * up, 1), ease='snap', dur=.5)
        m.bend(t, .2 - .07 * up, 'snap', .4).shrug(t, 6 * up, ease='soft', dur=.6)
    m.hand('B', 0, 'fist')


def breathe(m):
    m.groove(bounce=.012)
    for t in (0, 4):
        k = 1 if t == 0 else -1
        m.chest(t + 1.5, 'flow', pop=.8, pitch=-2, yaw=6 * k).chest(t + 3.4, 'flow', pop=-.6, pitch=18, yaw=-4 * k).head(t + 1.7, 'flow', pitch=-14, yaw=10 * k).head(t + 3.5, 'flow', pitch=12, yaw=0)
        m.arm('B', t + 1.5, U=(.8, -.6, -.2), F=(.5, -.6, .5), ease='flow').arm('B', t + 3.4, U=(.65, -.75, .2), F=(.05, -.45, .9), ease='flow').weight(t + 1.5, .5 * k, 'flow').shrug(t + 1.5, 9, ease='flow').shrug(t + 3.4, 0, ease='flow').bend(t + 3.4, .2, 'flow').bend(t + 1.4, .1, 'flow')
    m.hand('B', 0, 'cup')


moves = [
    dict(id='krump-stomp', label='Stomp', counts=8, energy=.8, family='footwork', roles='groove drive', mirrored=True, dance=stomp, home=BASE),
    dict(id='krump-jabs', label='Jab combination', counts=8, energy=.85, family='hits', roles='drive answer', mirrored=True, dance=jabs, home=BASE),
    dict(id='krump-chest', label='Chest pops', counts=8, energy=.7, family='hits', roles='answer lift groove suspense', mirrored=True, dance=chest_pops, home=BASE),
    dict(id='krump-swing', label='Arm swings', counts=8, energy=.95, family='reach', roles='drive impact', mirrored=True, dance=arm_swing, home=BASE),
    dict(id='krump-buck', label='Get buck', counts=8, energy=.95, family='footwork', roles='surge lift', mirrored=True, dance=buck, home=BASE),
    dict(id='krump-rumble', label='Rumble', counts=8, energy=.9, family='footwork', roles='surge lift', dance=rumble, home=BASE),
    dict(id='krump-prowl', label='Prowl', counts=8, energy=.55, family='flow', roles='rise groove', dance=prowl, home=BASE),
    dict(id='krump-kill', label='Kill-off', counts=8, energy=1, family='hits', roles='impact', dance=kill_off, home=BASE),
    dict(id='krump-breathe', label='Heavy breath', counts=8, energy=.3, family='flow', roles='calm release', dance=breathe, home=BASE),
    dict(id='krump-session', label='Krump session', chain='stomp jabs prowl swing chest buck kill -jabs', energy=.9, family='hits', roles='groove drive'),
]
