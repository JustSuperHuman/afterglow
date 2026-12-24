"""Glitch: animation dancing. Time stops, stutters and runs backwards; the joints move one at a time."""
label, prefix = 'Glitch', 'glitch'
tempo, poster = 104, 'glitch-machine'
HOME = dict(stance=.14, open=10, bend=.045)
TICK = dict(ease='bang', dur=.09)
BENT = dict(U=(.4, -.9, .15), F=(.05, .05, 1), P=(-1, 0, 0))


def mix(a, b, u):
    return tuple(x + (y - x) * u for x, y in zip(a, b))


def strobe(m):
    # A slow reach shown in ticks, as if every other frame were missing.
    a, b = dict(U=(.35, -.9, .2), F=(.1, -.3, 1)), dict(U=(.95, .35, .1), F=(.6, .9, .1))
    c = dict(U=(.5, -.2, .85), F=(-.75, .3, .6))
    n = 8
    for i in range(n):
        u = (i + 1) / n
        t = i * .25
        for s, one, two in (('L', a, b), ('R', a, c)):
            m.arm(s, t, U=mix(one['U'], two['U'], u), F=mix(one['F'], two['F'], u), **TICK)
        m.head(t, 'bang', .09, yaw=30 * u, pitch=-6 * u).chest(t, 'bang', .09, yaw=14 * u, roll=6 * u).bend(t, .045 + .07 * u, 'bang', .09)
    for i in range(n):
        u = (i + 1) / n
        t = 2 + i * .25
        for s, one, two in (('L', b, a), ('R', c, a)):
            m.arm(s, t, U=mix(one['U'], two['U'], u), F=mix(one['F'], two['F'], u), **TICK)
        m.head(t, 'bang', .09, yaw=30 * (1 - u), pitch=-6 * (1 - u)).chest(t, 'bang', .09, yaw=14 * (1 - u), roll=6 * (1 - u)).bend(t, .115 - .07 * u, 'bang', .09)
    m.weight(0, 0).weight(2, .5, 'soft', 1.6).hand('B', 0, 'blade').mirrored()


def machine(m):
    hit = dict(ease='bang', dur=.16)
    m.arm('L', 0, U=(.95, -.1, .2), F=(0, -1, .1), **hit).arm('R', 0, **BENT, **hit)
    m.head(.5, 'bang', .14, yaw=32).chest(1, 'bang', .16, yaw=18).arm('L', 1, U=(.95, -.1, .2), F=(.05, 0, 1), **hit).arm('L', 1.5, U=(.95, -.1, .2), F=(0, 1, .1), **hit)
    m.head(2, 'bang', .14, yaw=-10, roll=12).arm('R', 2, U=(.4, -.1, .95), F=(0, .1, 1), P=(0, -1, 0), **hit).arm('R', 2.5, U=(.4, -.1, .95), F=(-1, 0, .1), P=(0, -1, 0), **hit).chest(2.5, 'bang', .16, yaw=-8)
    m.arm('L', 3, U=(.4, -.9, .1), F=(.05, -.05, 1), P=(-1, 0, 0), **hit).head(3, 'bang', .14, yaw=0, roll=0).bend(3, .13, 'bang', .16).chest(3, 'bang', .16, yaw=0, pitch=16).bend(3.5, .045, 'bang', .16).chest(3.5, 'bang', .16, pitch=0)
    m.arm('R', 3.5, **BENT, **hit).step('L', 1, .14, .1, 10, lift=.04, dur=.25, ease='line', w=.3).step('L', 3, .14, 0, 10, lift=.04, dur=.25, ease='line', w=0).hips(1, 'bang', .16, yaw=8).hips(3, 'bang', .16, yaw=0)
    m.hand('B', 0, 'blade').mirrored()


def rewind(m):
    # Two counts of dancing, a freeze, and the same two counts backwards at double speed.
    frames = [
        (0, dict(U=(.4, -.9, .1), F=(.1, -.7, .7)), dict(U=(.4, -.9, .1), F=(.1, -.7, .7)), 0, 0, .05), (.5, dict(U=(.85, -.1, .4), F=(.2, .5, .9)), dict(U=(.5, -.8, -.2), F=(.3, -.6, .6)), 14, 8, .1),
        (1, dict(U=(.8, .6, .1), F=(.5, .85, .1)), dict(U=(.8, -.4, .3), F=(.3, -.1, 1)), 26, 14, .03), (1.5, dict(U=(.95, .2, .1), F=(.95, .1, .2)), dict(U=(.6, .1, .8), F=(-.7, .5, .5)), -6, -8, .09),
        (2, dict(U=(.6, -.3, .8), F=(-.8, .3, .4)), dict(U=(.9, .2, .1), F=(.9, .3, .1)), -26, -14, .13)]
    for t, left, right, head, chest, depth in frames:
        m.arm('L', t, **left, ease='flow').arm('R', t, **right, ease='flow').head(t, 'flow', yaw=head).chest(t, 'flow', yaw=chest).bend(t, depth, 'flow')
    m.arm('L', 2.6, **frames[-1][1], ease='line', dur=.1).arm('R', 2.6, **frames[-1][2], ease='line', dur=.1).head(2.6, 'line', .1, yaw=-26).chest(2.6, 'line', .1, yaw=-14).bend(2.6, .13, 'line', .1)
    for t, left, right, head, chest, depth in frames[::-1][1:]:
        at = 2.6 + (2 - t) * .5
        m.arm('L', at, **left, ease='flow').arm('R', at, **right, ease='flow').head(at, 'flow', yaw=head).chest(at, 'flow', yaw=chest).bend(at, depth, 'flow')
    m.step('L', 1, .24, .04, 16).step('L', 3.6, .14, 0, 10, dur=.35, w=0).hand('B', 0, 'soft').hand('B', 2, 'splay').hand('B', 3.2, 'soft').mirrored()


def crash(m):
    m.step('L', 0, .32, .06, 24, w=0).step('R', 0, .3, -.04, 24, w=None).bend(0, .2, 'fall', .25)
    pose = (dict(U=(.85, .45, .3), F=(.2, .9, .4)), dict(U=(.85, -.45, .15), F=(.75, -.6, .3)))
    m.arm('L', 0, **pose[0], ease='bang', dur=.2).arm('R', 0, **pose[1], ease='bang', dur=.2).head(0, 'bang', .2, yaw=-24, roll=10).chest(0, 'bang', .2, roll=10, pitch=8)
    # The picture tears: a tremble on the spot that dies away.
    for i in range(12):
        t, k = .5 + i * .125, (1 if i % 2 else -1) * (1 - i / 13)
        m.chest(t, 'line', .06, yaw=5 * k, side=.35 * k).head(t, 'line', .06, yaw=-24 + 7 * k)
        for s, p in zip('LR', pose):
            m.arm(s, t, U=(p['U'][0], p['U'][1] + .07 * k, p['U'][2]), F=(p['F'][0] + .1 * k, p['F'][1], p['F'][2] + .1 * k), ease='line', dur=.06)
    m.arm('B', 2.5, U=(.4, -.95, .1), F=(.1, -.9, .4), ease='fall', dur=.4).chest(2.5, 'fall', .4, pitch=34, yaw=0, roll=0, side=0).head(2.5, 'fall', .4, pitch=26, yaw=0, roll=0).bend(2.5, .26, 'fall', .4)
    for i in range(6):
        u = (i + 1) / 6
        t = 3 + i * .5
        m.chest(t, 'bang', .1, pitch=34 * (1 - u)).bend(t, .26 - .2 * u, 'bang', .1)
        if i > 2:
            m.head(t, 'bang', .1, pitch=26 * (1 - (i - 2) / 3))
        s = 'LR'[i % 2]
        m.arm(s, t, U=(.4 + .3 * u, -.95 + .8 * u, .1 + .3 * u), F=(.1, -.7 + 1.3 * u, .6), ease='bang', dur=.12)
    m.step('L', 6, .14, 0, 10, dur=.4, w=0).step('R', 6.5, .14, 0, 10, dur=.4, w=0).head(6, 'bang', .1, yaw=24).head(6.5, 'bang', .1, yaw=-24).head(7, 'bang', .1, yaw=0)
    m.arm('B', 7, U=(.6, -.3, .75), F=(-.5, .5, .7), ease='bang', dur=.12).arm('B', 7.5, U=(.6, -.7, .4), F=(-.3, 0, .9), ease='bang', dur=.12).hand('B', 0, 'splay').hand('B', 2.4, 'soft').hand('B', 5, 'blade')


def puppet(m):
    limp = dict(H=(.1, -1, .15))
    for i in range(4):
        up, down, k = ('L', 'R', 1) if i % 2 == 0 else ('R', 'L', -1)
        t = i * 2
        m.arm(up, t + .8, U=(.8, .35, .25), F=(.1, -1, .15), **limp, ease='rise', dur=.7).arm(up, t + 1.6, U=(.8, .35, .25), F=(-.25, -.9, .4), **limp, ease='soft', dur=.6).arm(down, t + .8, U=(.35, -.95, .05), F=(.08, -.95, .25), ease='fall', dur=.35)
        m.head(t + .8, 'soft', .6, roll=-14 * k, pitch=14).chest(t + .8, 'soft', .6, roll=9 * k, yaw=-6 * k).air(up, t + .8, .15, .16, .05, 10, pitch=30, dur=.6, w=.6).step(up, t + 1.9, .14, 0, 10, dur=.3, lift=0, ease='fall', w=0)
        m.bend(t + .8, .02, 'rise', .6).bend(t + 1.95, .13, 'fall', .3).shrug(t + .8, **{up: 10, down: 0}, ease='rise', dur=.6)
    m.hand('B', 0, 'soft')


def boot(m):
    m.bend(0, .24, 'soft', .8).chest(0, 'soft', .8, pitch=40, pop=-.6).head(0, 'soft', .8, pitch=30, yaw=0).arm('B', 0, U=(.3, -.95, .25), F=(.05, -.95, .3), ease='soft', dur=.8)
    # Powers up from the knees, one joint a count, with a little recoil at every stop.
    m.bend(1, .1, 'hit', .3).hips(1, 'hit', .3, pitch=0).chest(2, 'hit', .3, pitch=14, pop=.2).chest(3, 'hit', .3, pitch=0, pop=0).head(4, 'hit', .25, pitch=0)
    m.arm('L', 4.5, **BENT, ease='hit', dur=.22).arm('R', 5, **BENT, ease='hit', dur=.22).head(5.5, 'bang', .14, yaw=28).head(6, 'bang', .14, yaw=-28).head(6.5, 'bang', .14, yaw=0)
    m.arm('B', 6.5, U=(.9, .1, .1), F=(0, 1, .05), ease='hit', dur=.25).bend(6.5, .03, 'hit', .25).arm('B', 7, U=(.9, .1, .1), F=(.95, 0, .1), P=(0, -1, 0), ease='hit', dur=.25).hand('B', 0, 'soft').hand('B', 4.4, 'blade').hand('B', 7.4, 'soft')


def slow_motion(m):
    # Everything at a third of the speed, leaning back from something only the dancer can see.
    m.step('L', 0, .2, .1, 18).step('R', 0, .2, -.1, 24)
    m.bend(0, .07, 'flow').bend(3.6, .24, 'flow').hips(0, 'flow', pitch=0, z=0).hips(3.6, 'flow', pitch=-14, z=.06).chest(0, 'flow', pitch=0, yaw=0, roll=0).chest(3.6, 'flow', pitch=-26, yaw=16, roll=-8).head(0, 'flow', pitch=0, yaw=0).head(3.6, 'flow', pitch=-6, yaw=20)
    m.arm('B', 0, U=(.45, -.85, .2), F=(.15, -.5, .8), ease='flow').arm('L', 3.6, U=(.85, .1, -.35), F=(.8, .4, -.1), P=(0, -.3, 1), ease='flow').arm('R', 3.6, U=(.9, -.25, .1), F=(.6, .4, .6), P=(0, 0, 1), ease='flow')
    m.hips(6, 'flow', pitch=2, z=0).chest(6, 'flow', pitch=8, yaw=-12, roll=4).head(6, 'flow', pitch=4, yaw=-16).bend(6, .1, 'flow').arm('L', 6, U=(.55, -.4, .75), F=(-.3, .3, .9), ease='flow').arm('R', 6, U=(.7, -.6, .2), F=(.4, -.5, .75), ease='flow').weight(0, .1, 'flow').weight(3.6, -.5, 'flow').weight(6, .4, 'flow').hand('B', 0, 'splay')


def stutter(m):
    for i in range(32):
        t, k = i * .25, 1 if i % 2 else -1
        climb = i / 27 if i < 28 else (31 - i) / 4
        m.arm('L', t, U=(.8, -.6 + 1.2 * climb, .35), F=(.1 + .1 * k, .5 + .4 * climb, .8 - .5 * climb), ease='bang', dur=.16).arm('R', t, U=(.8, -.6 + 1.2 * climb, .35), F=(.1 - .1 * k, .5 + .4 * climb, .8 - .5 * climb), ease='bang', dur=.16)
        m.chest(t, 'bang', .12, side=.4 * k, pop=.5 * k)
        if i % 2 == 0:
            m.head(t, 'bang', .12, yaw=(-20, 0, 20, 0)[(i // 2) % 4])
        m.bend(t, (.05, .09)[i % 2] + .05 * (1 - climb), 'bang', .12)
    for i, s in enumerate('LRLRLRLR'):
        m.step(s, i + 1, .15, 0, 12, lift=.03, dur=.25, w=.25)
    m.hand('B', 0, 'blade')


moves = [
    dict(id='glitch-strobe', label='Strobe reach', counts=8, energy=.55, family='hits', roles='groove rise answer', mirrored=True, dance=strobe, home=HOME),
    dict(id='glitch-machine', label='Machine', counts=8, energy=.75, family='hits', roles='groove drive', mirrored=True, dance=machine, home=HOME),
    dict(id='glitch-rewind', label='Rewind', counts=8, energy=.75, family='arms', roles='drive answer', mirrored=True, dance=rewind, home=HOME),
    dict(id='glitch-crash', label='Crash and reboot', counts=8, energy=1, family='hits', roles='impact', dance=crash, home=HOME),
    dict(id='glitch-puppet', label='Cut strings', counts=8, energy=.5, family='flow', roles='groove answer calm', dance=puppet, home=HOME),
    dict(id='glitch-boot', label='Power up', counts=8, energy=.6, family='hits', roles='rise lift suspense', dance=boot, home=HOME),
    dict(id='glitch-slowmo', label='Bullet time', counts=8, energy=.3, family='flow', roles='calm release', dance=slow_motion, home=dict(HOME, facing=30)),
    dict(id='glitch-stutter', label='Stutter climb', counts=8, energy=.9, family='arms', roles='surge lift drive', dance=stutter, home=HOME),
    dict(id='glitch-render', label='Broken render', chain='machine strobe rewind puppet stutter machine crash -rewind', energy=.75, family='hits', roles='groove drive'),
]
