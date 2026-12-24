// Marshmallow mode: the JustGains crew drifts on and off stage in shifts, dances
// around the lead and the backup dancers, and pulls a gag on later drops.
// Everything is a pure function of the song time, the analysis and where the
// other dancers stand, so seeking, scrubbing and the overlay window agree.
// Units are stage units (the lead stands 2.5 tall); angles are radians.

/** The crew. `height` is on-stage height; `lag` offsets each dancer's clock in beats. */
export const crew = [
  { id: 'marshmallow-mal', style: 'krump', height: 1.05, lag: 0 },
  { id: 'marshmallow-pinky', style: 'liquid', height: 1, lag: 1 },
  { id: 'marshmallow-toast', style: 'jumpstyle', height: 1.15, lag: .5 },
  { id: 'marshmallow-minty', style: 'cinematic', height: 1.05, lag: 1.5 },
  { id: 'marshmallow-lilac', style: 'contemporary', height: 1, lag: 2 },
  { id: 'marshmallow-sky', style: 'amapiano', height: .95, lag: 2.5 },
  { id: 'marshmallow-bitty', style: 'waacking', height: .6, lag: 3 },
];

/** Marks around the lead. Each stint on stage takes a free one. */
export const spots = [
  { x: -2.05, z: -.05, turn: .35 }, { x: 2.05, z: -.05, turn: -.35 },  // clear of the backup marks
  { x: -2.85, z: -1.6, turn: .3 }, { x: 2.85, z: -1.6, turn: -.3 },
  { x: -1.2, z: -2.2, turn: .15 }, { x: 1.2, z: -2.2, turn: -.15 },
  { x: 1.15, z: 1.2, turn: -.25 }, { x: -1.15, z: 1.2, turn: .25 },
  { x: 0, z: -2.7, turn: 0 },
];

/** Gags in the order they come round, with their length in beats. */
// Team routines, group workouts and partner routines need the group-move library
// (assets/public/motions/group.json.gz); without it they are skipped.
export const gags = [
  { kind: 'domino', beats: 12 },
  { kind: 'team', beats: 20 },
  { kind: 'flip', beats: 10 },
  { kind: 'partners', beats: 16 },
  { kind: 'inflate', beats: 8 },
  { kind: 'workout', beats: 20 },
  { kind: 'conga', beats: 20 },
  { kind: 'team', beats: 20 },
  { kind: 'tower', beats: 16 },
  { kind: 'partners', beats: 16 },
  { kind: 'swap', beats: 8 },
  { kind: 'workout', beats: 20 },
];
const needsMoves = { team: 'team', workout: 'workout', partners: 'pair' };
export const entrances = ['spring', 'drop', 'slide', 'cannon', 'walk'];
export const exits = ['walk', 'sink', 'launch', 'roll', 'yank'];
const MOVE = 2; // beats an entrance or exit takes

const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const smooth = v => { const u = clamp(v); return u * u * (3 - 2 * u); };
const outCubic = v => 1 - (1 - clamp(v)) ** 3;
const inCubic = v => clamp(v) ** 3;
const outBack = v => { const u = clamp(v) - 1; return 1 + 2.4 * u ** 3 + 1.4 * u ** 2; };
/** Decaying wobble after an impact: 1 at dt = 0, settling to 0. */
const wobble = (dt, rate = 7, freq = 14) => dt < 0 ? 0 : Math.exp(-dt * rate) * Math.cos(dt * freq);
const lerp = (a, b, u) => a + (b - a) * u;
const hop = (u, height) => 4 * height * clamp(u) * (1 - clamp(u));
const wing = spot => Math.sign(spot.x) || 1;
/**
 * Move between two floor points around the lead instead of through anyone: step out
 * past the backup marks' ring, swing round, and step back in.
 */
const CLEAR = 3.05;
function around(p, from, to, u) {
  const r0 = Math.hypot(from.x, from.z), r1 = Math.hypot(to.x, to.z), a0 = Math.atan2(from.x, from.z);
  let da = Math.atan2(to.x, to.z) - a0; da = Math.atan2(Math.sin(da), Math.cos(da));
  const base = lerp(r0, r1, smooth(u)), out = smooth(u / .3) * smooth((1 - u) / .3) * (Math.abs(da) > .05 ? 1 : 0);
  const r = base + Math.max(0, CLEAR - base) * out, a = a0 + da * smooth((u - .25) / .5);
  p.x = Math.sin(a) * r; p.z = Math.cos(a) * r;
}
function random(seed) { let s = seed >>> 0; return () => { s = (s + 0x6D2B79F5) >>> 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }

/**
 * Stints and gag windows for a track. Deterministic for a given analysis and crew.
 * A few marshmallows open the first drop; at phrase starts some leave and others
 * arrive, as many as the phrase's energy calls for. Gags call their cast on stage
 * beforehand and nobody leaves mid-gag. Everyone comes out for the finale.
 * `available`: crew indices that are loaded (the lead's own marshmallow is skipped).
 */
/** Seconds per loop of a clip, matching the choreographer's seam-blended looping. */
const cycleOf = duration => Math.max(.05, duration) - Math.min(.32, Math.max(.05, duration) * .12);
/** A partner's offset from the couple's midpoint at `t` seconds (the couple dances in place). */
export function partnerOffset(pair, role, t) {
  const a = pair.a.path, b = pair.b.path, n = Math.min(a.length, b.length) / 2, f = clamp(t * pair.fps, 0, n - 1), i = Math.min(n - 2, Math.floor(f)), u = f - i;
  const at = (path, k) => [lerp(path[i * 2 + k], path[i * 2 + 2 + k], u)];
  const ax = at(a, 0)[0], az = at(a, 1)[0], bx = at(b, 0)[0], bz = at(b, 1)[0], mx = (ax + bx) / 2, mz = (az + bz) / 2;
  return role === 'a' ? { x: ax - mx, z: az - mz } : { x: bx - mx, z: bz - mz };
}
/** Couples dance around these centres, clear of the lead and the backup marks. */
const coupleSpots = [{ x: -2.6, z: -2.3 }, { x: 2.6, z: -2.3 }, { x: 0, z: -3.1 }];
/**
 * Chorus-line slots for team routines and workouts, facing the audience. Floor work
 * (push-ups, burpees) lays everyone out head to feet, so a workout's back row stands
 * further upstage, clear of the lead's and the backups' feet.
 */
function formation(n, depth = -2.5) {
  const back = Math.min(n, 5), slots = [];
  for (let k = 0; k < back; k++) slots.push({ x: back === 1 ? 0 : lerp(-2.8, 2.8, k / (back - 1)), z: depth });
  const front = [{ x: -2.3, z: 1.3 }, { x: 2.3, z: 1.3 }];
  for (let k = 0; k < n - back; k++) slots.push(front[k]);
  return slots;
}

/**
 * `moves`: group-move metadata ({ id, label, kind, duration, pair, role, path, fps, turn }).
 * Team routines and workouts bring the whole crew into a chorus line (the lead and any
 * backups join in); partner routines pair up whoever is on stage for a two-person capture.
 */
export function crewSchedule(data, available = crew.map((_, i) => i), moves = []) {
  const period = 60 / (data?.bpm || 120);
  const impacts = (data?.cues ?? []).filter(c => c.type === 'impact').map(c => c.time);
  const end = data?.live ? Infinity : (data?.duration ?? 0);
  const entrance = impacts[0] ?? (data?.live ? Infinity : end * .2);
  const finale = Number.isFinite(end) ? end - 8 * period : Infinity;
  const rand = random(Math.round((data?.bpm ?? 0) * 1000 + (data?.duration ?? 0) * 10 + available.length));
  const pick = list => list[Math.floor(rand() * list.length) % list.length];
  const shuffle = list => list.map(v => [rand(), v]).sort((a, b) => a[0] - b[0]).map(([, v]) => v);
  const phrases = (data?.phrases ?? []).filter(p => p.start > entrance + 4 * period && p.start < finale - 4 * period);
  const peak = Math.max(1e-6, ...phrases.map(p => p.energy ?? 0));

  // Gag windows on later drops and phrase starts, at least eight beats apart.
  const triggers = [...impacts.slice(1), ...(data?.phrases ?? []).map(p => p.start)].filter(t => t > entrance + 16 * period).sort((a, b) => a - b);
  const shuffled = kind => { const list = moves.filter(m => m.kind === kind && (kind !== 'pair' || m.role === 'a')); return list.map(v => [rand(), v]).sort((a, b) => a[0] - b[0]).map(([, v]) => v); };
  const pool = { team: shuffled('team'), workout: shuffled('workout'), pair: shuffled('pair') }, used = { team: 0, workout: 0, pair: 0 };
  const next = kind => pool[kind][used[kind]++ % pool[kind].length];
  const menu = gags.filter(g => !needsMoves[g.kind] || pool[needsMoves[g.kind]].length);
  const windows = []; let free = entrance + 16 * period;
  for (const start of triggers) {
    if (start < free || !available.length) continue;
    const gag = { ...menu[windows.length % menu.length] };
    if (gag.kind === 'team') { const m = next('team'); Object.assign(gag, { move: m.id, label: m.label, duration: m.duration }); }
    else if (gag.kind === 'workout') { const a = next('workout'), b = next('workout'); Object.assign(gag, { move: a.id, then: b.id, label: `${a.label}, then ${b.label.toLowerCase()}`, sets: [a, b].map(m => ({ id: m.id, duration: m.duration })) }); }
    else if (gag.kind === 'partners') {
      const m = next('pair'), a = m, b = moves.find(x => x.pair === m.pair && x.role === 'b');
      const n = Math.min(a.path.length, b.path.length) / 2, gaps = Array.from({ length: n }, (_, i) => Math.hypot(a.path[i * 2] - b.path[i * 2], a.path[i * 2 + 1] - b.path[i * 2 + 1]));
      // Steady-spaced takes (jacks, squats, marches) loop; the rest play once.
      const loop = Math.max(...gaps) - Math.min(...gaps) < .15, duration = Math.min(a.duration, b.duration);
      gag.beats = loop ? 18 : Math.round(clamp(Math.ceil(duration / period) + 2 * IN, 12, 34));
      Object.assign(gag, { move: m.pair, label: m.label, pair: { a, b, fps: a.fps, turn: a.turn, loop, duration } });
    }
    const stop = start + gag.beats * period;
    if (stop > finale - 4 * period) break;
    windows.push({ ...gag, start, end: stop, cast: [], spots: {} });
    free = stop + 8 * period;
  }
  const lead = 3.5 * period, locked = t => windows.some(w => t >= w.start - lead - period && t < w.end + period);

  const stints = crew.map(() => []);
  const current = i => stints[i].at(-1)?.end === Infinity ? stints[i].at(-1) : undefined;
  const present = () => available.filter(i => current(i));
  const bringOn = (i, t, style) => {
    if (current(i)) return;
    const last = stints[i].at(-1), at = last ? Math.max(t, last.end + (MOVE + .5) * period) : t;
    const taken = new Set(present().map(k => current(k).spot));
    const open = spots.map((_, k) => k).filter(k => !taken.has(k));
    stints[i].push({ start: at, end: Infinity, spot: pick(open.length ? open : spots.map((_, k) => k)), enter: style ?? pick(entrances), exit: '' });
  };
  const sendOff = (i, t) => { const s = current(i); s.end = t; s.exit = pick(exits); };
  const rested = (i, t) => t >= current(i).start + (MOVE + 8) * period;

  const events = [{ t: entrance, kind: 'open' }, ...phrases.map(p => ({ t: p.start, kind: 'phrase', p })), ...windows.map(w => ({ t: w.start - lead, kind: 'gag', w })), { t: finale, kind: 'finale' }]
    .filter(e => Number.isFinite(e.t)).sort((a, b) => a.t - b.t);
  for (const e of events) {
    if (e.kind === 'open') {
      shuffle(available).slice(0, Math.min(3, available.length)).forEach((i, k) => bringOn(i, e.t + k * .5 * period));
    } else if (e.kind === 'phrase') {
      if (locked(e.t)) continue;
      const on = present(), target = Math.round(clamp(2 + (e.p.energy ?? 0) / peak * 3.4, 2, Math.min(5, available.length)));
      // Rotate even when the count holds, so the faces on stage keep changing.
      const leaving = Math.max(0, on.length - target) + (on.length >= target && rand() < .6 ? 1 : 0);
      const tired = shuffle(on.filter(i => rested(i, e.t))).slice(0, leaving);
      tired.forEach((i, k) => sendOff(i, e.t + k * .5 * period));
      const benched = shuffle(available.filter(i => !current(i) && !tired.includes(i)));
      benched.slice(0, Math.max(0, target - (on.length - tired.length))).forEach((i, k) => bringOn(i, e.t + (k + 1) * period));
    } else if (e.kind === 'gag') {
      const w = e.w, on = present();
      let cast;
      if (['domino', 'conga', 'team', 'workout'].includes(w.kind)) cast = [...available];
      else if (w.kind === 'partners') { cast = on.length >= 2 ? on.slice(0, 6) : [...on, ...available.filter(i => !on.includes(i)).slice(0, 2 - on.length)]; cast = cast.slice(0, cast.length - cast.length % 2); }
      else if (w.kind === 'tower') cast = [...available].sort((a, b) => crew[b].height - crew[a].height).slice(0, 4);
      else cast = on.length >= 3 ? on : [...on, ...available.filter(i => !on.includes(i)).slice(0, 3 - on.length)];
      // Late arrivals rush in so they land just before the gag starts.
      cast.filter(i => !current(i)).forEach((i, k) => bringOn(i, e.t + k * .2 * period, k % 2 ? 'slide' : 'drop'));
      cast = cast.filter(i => current(i).start + MOVE * period <= w.start + period);
      if (w.kind === 'partners') cast = cast.slice(0, cast.length - cast.length % 2);
      if (w.kind === 'inflate') w.star = pick(cast);
      w.cast = ['tower', 'partners'].includes(w.kind) ? cast : cast.slice().sort((a, b) => spots[current(a).spot].x - spots[current(b).spot].x);
      for (const i of w.cast) w.spots[i] = current(i).spot;
      if (w.kind === 'partners') {
        // Pair neighbours, then send each couple to the free couple spot nearest them.
        w.cast.sort((a, b) => spots[w.spots[a]].x - spots[w.spots[b]].x);
        const free = coupleSpots.map((_, k) => k); w.centres = [];
        for (let c = 0; c < w.cast.length / 2; c++) {
          const mx = (spots[w.spots[w.cast[c * 2]]].x + spots[w.spots[w.cast[c * 2 + 1]]].x) / 2, mz = (spots[w.spots[w.cast[c * 2]]].z + spots[w.spots[w.cast[c * 2 + 1]]].z) / 2;
          const k = free.sort((a, b) => Math.hypot(coupleSpots[a].x - mx, coupleSpots[a].z - mz) - Math.hypot(coupleSpots[b].x - mx, coupleSpots[b].z - mz)).shift() ?? 0;
          w.centres.push(coupleSpots[k]);
        }
      }
    } else {
      available.filter(i => !current(i)).forEach((i, k) => bringOn(i, e.t + k * .5 * period, k % 2 ? 'cannon' : 'spring'));
    }
  }
  return { period, entrance, windows, finale, stints };
}

const squash = (p, amount) => { const k = 1 - clamp(amount, -.6, .82), side = 1 / Math.sqrt(k); p.sy *= k; p.sx *= side; p.sz *= side; };  // volume-preserving

function enter(p, m, style, spot, u) {
  const h = m.height, s = wing(spot);
  if (style === 'spring') { p.y = lerp(-h * 1.15, 0, outBack(u)); squash(p, -.35 * (1 - u)); }
  else if (style === 'drop') { p.y = 7 * (1 - u * u); squash(p, -.25 * (1 - u)); }
  else if (style === 'slide') { p.x = lerp(s * 6.5, spot.x, outCubic(u)); p.roll = s * .45 * (1 - outCubic(u)); p.yaw = lerp(-s * 1.2, spot.turn, outCubic(u)); }
  else if (style === 'walk') { p.x = lerp(s * 6.5, spot.x, smooth(u)); p.yaw = lerp(-s * Math.PI / 2, spot.turn, smooth((u - .7) / .3)); p.y = Math.abs(Math.sin(u * Math.PI * 4)) * h * .08; }
  else { p.x = lerp(0, spot.x, u); p.z = lerp(-5, spot.z, u); p.y = hop(u, 4.5); p.pitch = Math.PI * 2 * smooth(u); p.pivot = h * .5; }
}

function leave(p, m, style, spot, u) {
  const h = m.height, s = wing(spot);
  if (style === 'walk') { p.yaw = lerp(spot.turn, s * Math.PI / 2, smooth(u / .25)); p.x = lerp(spot.x, s * 6.5, smooth((u - .15) / .85)); p.y = Math.abs(Math.sin(u * Math.PI * 4)) * h * .08; }
  else if (style === 'sink') { p.y = -h * 1.15 * smooth(u); squash(p, -.3 * Math.sin(Math.PI * u)); }
  else if (style === 'launch') { const k = (u - .25) / .75; if (k < 0) squash(p, .35 * Math.sin(Math.PI * u / .25)); else { p.y = 9 * inCubic(k) + k * 2; squash(p, -.4 * clamp(k * 4)); } }
  else if (style === 'roll') { const k = smooth(u); p.x = lerp(spot.x, s * 6.5, k); p.roll = -s * Math.PI * 3 * k; p.pivot = h * .5; }
  else { const k = inCubic(u); p.z = lerp(spot.z, -7, k); p.pitch = .5 * smooth(u / .3); squash(p, -.35 * smooth(u / .4)); p.y = hop(u, .3); }
  p.visible = u < 1;
}

function domino(p, g, b, rank, spot) {
  const dir = spot.x < 0 ? 1 : -1, start = rank * .75, recover = g.beats - 3.2, fall = 1.45;
  let angle = 0;
  // Spring back up past vertical, then settle.
  if (b >= recover) angle = fall * (1 - smooth((b - recover) / 1.2)) - .2 * Math.sin(Math.PI * clamp(b - recover - 1.2));
  else if (b >= start) { const u = (b - start) / .6; angle = u < 1 ? fall * u * u : fall - .12 * Math.abs(wobble(b - start - .6, 5, 16)); }
  p.roll = -dir * angle;
}

function flip(p, m, b, rank) {
  const u = (b - rank * .75) / 1.4;
  if (u <= 0) return;
  if (u < 1) { p.y += hop(u, m.height * 1.1); p.pitch = -Math.PI * 2 * smooth(u); p.pivot = m.height * .5; }
  else squash(p, .35 * wobble(u - 1, 3, 10));
}

function inflate(p, g, b, index, spot) {
  const pop = 4, center = spots[g.spots[g.star]];
  if (index === g.star) {
    if (b < pop) { const grow = 1 + 1.1 * smooth(b / pop); p.sx *= grow; p.sy *= grow; p.sz *= grow; p.roll = Math.sin(b * Math.PI * 4) * .04 * b; }
    else { const dt = b - pop; squash(p, dt < .15 ? .8 : .7 * Math.max(0, wobble(dt - .15, 2.2, 5))); }  // POP: pancake, then spring back
    return;
  }
  // Everyone else leans away as it swells, then gets blown back by the pop.
  const dx = spot.x - center.x, dz = spot.z - center.z, d = Math.hypot(dx, dz) || 1;
  const lean = b < pop ? smooth((b - 1.5) / 2.5) * .25 : .25 * (1 - smooth((b - pop) / 3));
  const blast = b >= pop ? Math.sin(Math.PI * clamp((b - pop) / 3)) * 1.1 / Math.max(1, d) : 0;
  p.x += dx / d * blast; p.z += dz / d * blast; p.y += b >= pop ? hop((b - pop) / 1.2, .6) : 0;
  p.pitch = -lean * (dz / d); p.roll = lean * (dx / d);
}

/** The conga ring's radius at a bearing: an ellipse around the lead, outside the backup marks. */
const ring = a => 1 / Math.hypot(Math.sin(a) / 3.1, Math.cos(a) / 2.6);

function conga(p, m, g, b, rank, spot, beatPosition) {
  const w = smooth(b / 4) * (1 - smooth((b - (g.beats - 4)) / 4)), offset = rank / Math.max(1, g.cast.length) * .85;
  const loop = t => (t / g.beats * 1.25 - offset) * Math.PI * 2, a = loop(b);
  // Step out to the ring on your own bearing, then travel along it; leaving is the reverse.
  // Bearings are unwrapped so everyone only ever moves forward with the line: joiners fall in
  // from behind, leavers carry on round to their mark. Nobody reverses or flips across the stage.
  const home = Math.atan2(spot.x, spot.z), turn = Math.PI * 2;
  const from = b < g.beats / 2 ? home + turn * Math.floor((loop(4) - home) / turn) : home + turn * Math.ceil((loop(g.beats - 4) - home) / turn);
  const angle = lerp(from, a, smooth((w - .25) / .75)), r = lerp(Math.hypot(spot.x, spot.z), ring(angle), smooth(w / .25));
  p.x = Math.sin(angle) * r; p.z = Math.cos(angle) * r;
  p.yaw = lerp(spot.turn, a + Math.PI / 2, w);
  p.y += w * Math.abs(Math.sin(Math.PI * beatPosition)) * m.height * .12;
}

function tower(p, m, g, b, rank, spot) {
  // The biggest four stack up on the base's mark, wobble, and topple.
  const base = spots[g.spots[g.cast[0]]];
  let y = 0; for (let k = 0; k < rank; k++) y += crew[g.cast[k]].height * .78;  // feet sink onto the soft top below
  // Walk round to the foot of the tower, then hop up onto whoever is below.
  const reach = Math.hypot(base.x, base.z) || 1, foot = { x: base.x * (1 + .9 / reach), z: base.z * (1 + .9 / reach) };
  const walk = clamp((b - rank * 1.2) / 2), climb = b - rank * 1.2 - 2, topple = 10.5, down = b - topple;
  if (down < 0) {
    const u = smooth(climb);
    if (climb <= 0) around(p, spot, rank ? foot : base, walk); else { p.x = lerp(foot.x, base.x, u); p.z = lerp(foot.z, base.z, u); }
    if (rank === 0 && climb > 0) { p.x = base.x; p.z = base.z; }
    p.y = lerp(0, y, u) + (climb > 0 && climb < 1 ? hop(climb, .9) : 0);
    p.yaw = lerp(spot.turn, 0, smooth(walk));
    if (climb >= 1) p.roll = Math.sin((b - 4) * Math.PI) * .018 * (rank + 1) * clamp((b - 4) / 6);
    if (climb >= 1 && climb < 2) squash(p, .25 * wobble(climb - 1, 5, 12));
    p.stacked = climb > 0;
    return;
  }
  // Topple: each tips outward, away from centre stage (fanning out a little), drops, gets up and trots home.
  const fallen = smooth(down / 1.1), up = smooth((down - 2.4) / 1.4), home = smooth((down - 3.4) / 2);
  const out = Math.hypot(base.x, base.z) || 1, ux = base.x / out, uz = base.z / out, fan = (rank % 2 ? 1 : -1) * .35 * rank;
  const fx = ux * (.6 + rank * .45) + uz * fan, fz = uz * (.6 + rank * .45) - ux * fan, f = Math.hypot(fx, fz);
  around(p, { x: base.x + fx * fallen, z: base.z + fz * fallen }, spot, home);
  p.y = y * (1 - fallen * fallen) + (home > 0 && home < 1 ? hop(home, .5) : 0);
  const tip = 1.4 * fallen * (1 - up); p.pitch = fz / f * tip; p.roll = -fx / f * tip; p.yaw = lerp(0, spot.turn, home);
  p.stacked = home < 1;  // back in the crowd only once it has landed on its mark
  if (down > 1.1 && down < 2) squash(p, .3 * wobble(down - 1.1, 4, 12));
}

function swap(p, m, g, b, rank, spot) {
  const lag = rank * .2, sink = smooth((b - lag) / 1.4), rise = (b - 4 - lag) / 1.2, n = g.cast.length;
  // Pop up on a neighbour's mark (the cast is ordered left to right), so the hop home is short.
  const other = spots[g.spots[g.cast[(rank ^ 1) < n ? rank ^ 1 : Math.max(0, rank - 1)]]];
  if (b < 4 + lag) { p.y = -m.height * 1.1 * sink; squash(p, -.3 * Math.sin(Math.PI * sink)); p.visible = sink < .999; return; }
  // Pop up on somebody else's mark, look around, and hop home.
  const back = smooth((b - 5.3 - lag) / 1.3);  // everyone is home by beat 7.8
  p.x = lerp(other.x, spot.x, back); p.z = lerp(other.z, spot.z, back);
  p.y = lerp(-m.height * 1.1, 0, outBack(rise)) + (back > 0 && back < 1 ? hop(back, .7) : 0);
  p.yaw = lerp(other.turn + Math.sin(b * 2.5) * .7 * (1 - back), spot.turn, back);
}

/** Beats a chorus line takes to form (and to break up at the end). */
const IN = 3;
/** Routine weight: eases in once everyone is in place, out before they head back. */
const routineWeight = (b, beats, lead = 1.5) => smooth((b - lead) / 1) * (1 - smooth((b - (beats - lead - 1)) / 1));

/** The cue a team routine or workout gives at `b` beats into its window (shared by the crew, lead and backups). */
function groupCue(g, b, period) {
  const weight = routineWeight(b, g.beats, IN);
  if (g.kind === 'team') return { id: g.move, time: Math.max(0, (b - IN) * period), loop: true, weight };
  // Workout: two sets, each rep landing on the beat. A short shake-out between sets.
  const half = g.beats / 2, second = b >= half, set = g.sets[second ? 1 : 0], cycle = cycleOf(set.duration);
  const reps = Math.max(1, Math.round(cycle / period)), since = second ? b - half : b - IN;
  const gap = second ? smooth((b - half) / .6) : 1 - smooth((b - (half - .6)) / .6);
  return { id: set.id, time: Math.max(0, since / reps) * cycle, loop: true, weight: weight * gap };
}

function team(p, g, b, rank, spot) {
  const slot = formation(g.cast.length, g.kind === 'workout' ? -2.95 : -2.5)[rank], into = clamp(b / IN), out = clamp((b - (g.beats - IN)) / IN);
  if (b < g.beats - IN) around(p, spot, slot, into); else around(p, slot, spot, out);
  p.yaw = lerp(spot.turn, 0, into * (1 - out));
}

function partners(p, m, g, b, rank, spot, period) {
  const couple = Math.floor(rank / 2), role = rank % 2 ? 'b' : 'a', pair = g.pair, centre = g.centres[couple];
  // Mocap metres to this couple's size. Marshmallows are wider than people, so a close
  // hold keeps each partner at least a body-width from the middle instead of overlapping.
  const partner = crew[g.cast[rank ^ 1]], size = (m.height + (partner?.height ?? m.height)) / 2, scale = size / 1.75, room = size * .42;
  const start = IN, end = g.beats - IN, time = t => { const s = Math.max(0, (t - start) * period); return pair.loop ? s % cycleOf(pair.duration) : Math.min(s, pair.duration); };
  const place = t => {
    const o = partnerOffset(pair, role, time(t)), d = Math.hypot(o.x, o.z) * scale, k = d > 1e-6 ? Math.max(d, room) / d * scale : 0;
    return { x: centre.x + (k ? o.x * k : (role === 'a' ? -room : room)), z: centre.z + o.z * k };
  };
  if (b < start) around(p, spot, place(start), b / start);
  else if (b < end) { const at = place(b); p.x = at.x; p.z = at.z; }
  else around(p, place(end), spot, (b - end) / IN);
  // The capture carries its own heading; turn the couple so A stands on the left.
  p.yaw = lerp(spot.turn, -pair.turn, smooth(b / start) * (1 - smooth((b - end) / IN)));
  p.routine = { id: `${pair.a.pair}/${role}`, time: time(Math.min(b, end)), loop: pair.loop, weight: routineWeight(b, g.beats, IN) };
}

/**
 * The lead's and backups' part in a team routine or group workout, or undefined.
 * Partner routines and the other gags belong to the crew alone.
 */
export function ensembleCue(time, schedule) {
  const g = schedule.windows.find(w => time >= w.start && time < w.end && (w.kind === 'team' || w.kind === 'workout'));
  return g && g.cast.length ? groupCue(g, (time - g.start) / schedule.period, schedule.period) : undefined;
}

/**
 * Keep marshmallows out of the other dancers and out of each other.
 * `obstacles`: [{ x, z, r, backup? }] for the lead and any visible backups.
 * Near a backup, a free marshmallow turns to face it every other bar: a little dance-off.
 */
function makeRoom(poses, obstacles, beatPosition) {
  const grounded = p => p.visible && !p.stacked && p.y < p.height * .8;
  // Avoidance fades in as a marshmallow comes down, so a landing eases aside instead of snapping.
  const footing = p => 1 - smooth(p.y / (p.height * .8));
  for (let pass = 0; pass < 2; pass++) for (let i = 0; i < poses.length; i++) for (let j = i + 1; j < poses.length; j++) {
    const a = poses[i], b = poses[j];
    // A gag's cast moves as one choreographed group; they may squish past each other.
    if (!grounded(a) || !grounded(b) || (a.cast && b.cast)) continue;
    const dx = b.x - a.x, dz = b.z - a.z, d = Math.hypot(dx, dz), min = (a.height + b.height) * .36;
    if (d >= min) continue;
    // Push apart along the line between their marks, not their live offset: when
    // choreographed paths cross, the direction never flips and nobody teleports.
    const hx = b.home.x - a.home.x, hz = b.home.z - a.home.z, h = Math.hypot(hx, hz) || 1;
    const push = (min - d) / 2 * Math.min(footing(a), footing(b)), nx = hx / h, nz = hz / h;
    a.x -= nx * push; a.z -= nz * push; b.x += nx * push; b.z += nz * push;
  }
  // Dancers win: the obstacle pass runs last, so crew spacing can never shove anyone into one.
  for (const p of poses) {
    if (!grounded(p)) continue;
    const r = p.height * .4, k = footing(p);
    for (const o of obstacles) {
      const dx = p.x - o.x, dz = p.z - o.z, d = Math.hypot(dx, dz), min = o.r + r;
      if (o.backup && p.free && d < min + 1.3) {
        const face = smooth(Math.sin(Math.PI * beatPosition / 4) * 3) * smooth((min + 1.3 - d) / .4);  // every other bar, fading with distance
        p.yaw = lerp(p.yaw, Math.atan2(o.x - p.x, o.z - p.z), face * .8);
        p.y += face * Math.abs(Math.sin(Math.PI * beatPosition)) * p.height * .1;
      }
      if (d >= min) continue;
      const push = (min - d) * k, nx = d > 1e-6 ? dx / d : (Math.sign(p.x - o.x) || 1), nz = d > 1e-6 ? dz / d : 0;
      p.x += nx * push; p.z += nz * push;
      p.y += push * .35; p.roll += -nx * push * .5;  // a bump: hop and tip away
    }
  }
}

/**
 * Where and how each crew member stands at `time`: one placement per crew member.
 * `frame` is the lead's analysis sample (beat pulse and position), or undefined.
 * `obstacles` are the other dancers' footprints on the floor.
 */
export function crewPose(time, schedule, frame, obstacles = []) {
  const { period, windows, finale, stints } = schedule;
  const beat = frame?.beat ?? 0, beatPosition = frame?.beatPosition ?? time / period;
  const gag = windows.find(w => time >= w.start && time < w.end);
  const poses = crew.map((m, index) => {
    const stint = stints[index].find(s => time >= s.start && time < s.end + MOVE * period);
    const p = { x: 0, y: 0, z: 0, yaw: 0, pitch: 0, roll: 0, pivot: 0, sx: 1, sy: 1, sz: 1, visible: false, height: m.height, stacked: false, free: false, routine: undefined };
    if (!stint) return p;
    const spot = spots[stint.spot];
    Object.assign(p, { x: spot.x, z: spot.z, yaw: spot.turn, visible: true, home: spot });
    const b = (time - stint.start) / period;
    if (b < MOVE) enter(p, m, stint.enter, spot, b / MOVE);
    else if (time >= stint.end) leave(p, m, stint.exit, spot, (time - stint.end) / (MOVE * period));
    else {
      squash(p, .4 * wobble(b - MOVE, 1.8, 4.5));  // landing
      const rank = gag ? gag.cast.indexOf(index) : -1;
      if (rank >= 0) {
        p.cast = true;
        const g = (time - gag.start) / period;
        if (gag.kind === 'domino') domino(p, gag, g, rank, spot);
        else if (gag.kind === 'flip') flip(p, m, g, rank);
        else if (gag.kind === 'inflate') inflate(p, gag, g, index, spot);
        else if (gag.kind === 'conga') conga(p, m, gag, g, rank, spot, beatPosition);
        else if (gag.kind === 'tower') tower(p, m, gag, g, rank, spot);
        else if (gag.kind === 'swap') swap(p, m, gag, g, rank, spot);
        else if (gag.kind === 'team' || gag.kind === 'workout') { team(p, gag, g, rank, spot); p.routine = groupCue(gag, g, period); }
        else if (gag.kind === 'partners') partners(p, m, gag, g, rank, spot, period);
      } else p.free = true;
      if (time > finale) { const u = smooth((time - Math.max(finale, stint.start + MOVE * period)) / (2 * period)); p.y += u * Math.abs(Math.sin(Math.PI * beatPosition)) * m.height * .3; p.yaw = lerp(p.yaw, 0, u); }  // cheer facing the audience
    }
    squash(p, .07 * beat);
    return p;
  });
  makeRoom(poses, obstacles, beatPosition);
  return poses;
}

/** The gag in play, for the controls. */
export function crewGag(time, schedule) {
  return schedule.windows.find(w => time >= w.start && time < w.end)?.kind;
}

/** The gag in play with its routine's name ("Macarena", "Salsa couple"), for the controls. */
export function crewActivity(time, schedule) {
  const w = schedule.windows.find(w => time >= w.start && time < w.end);
  return w ? { kind: w.kind, label: w.label ?? '' } : undefined;
}
