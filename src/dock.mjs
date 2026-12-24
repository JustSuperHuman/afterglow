// The floating controls' geometry: where the card sits, when an edge takes hold of it, and the
// outline that runs from a loose rounded card to a shape the screen edge seems to have grown.
// Everything here is plain numbers, so the same rules hold in the app window, a browser and a test.

/** @typedef {'left'|'right'|'top'|'bottom'} Side */
/** @typedef {{ dock: Side | null, u: number, v: number }} Placement  Centre of the card, as a share of the screen. */

export const card = { width: 316, rest: 64, tab: { width: 58, height: 158 }, radius: 24, fillet: 18, inset: 12 };
/** An edge takes the card when it comes this close, and lets go once the pointer pulls this far away. */
export const reach = { card: 14, pointer: 34, release: 118 };
const sides = /** @type {Side[]} */ (['left', 'right', 'top', 'bottom']);
const clamp = (value, low, high) => Math.max(low, Math.min(Math.max(low, high), value));

const gaps = ({ x, y, width = 0, height = 0 }, area) => ({ left: x, right: area.width - x - width, top: y, bottom: area.height - y - height });

/** Which edge holds a card being dragged. Holding on is easier than taking hold, so it never flickers. */
export function dockFor(pointer, rect, area, held = null) {
  const near = gaps(pointer, area), edge = gaps(rect, area);
  if (held && near[held] <= reach.release) {
    const other = sides.filter(side => side !== held && near[side] < reach.pointer && near[side] < near[held]).sort((a, b) => near[a] - near[b])[0];
    return other ?? held;
  }
  return sides.filter(side => near[side] < reach.pointer || edge[side] < reach.card).sort((a, b) => Math.min(near[a], edge[a]) - Math.min(near[b], edge[b]))[0] ?? null;
}

/** Where the pointer holds the card right after it comes off an edge: the card always lands on the free side. */
export function grabAfter(side, width = card.width, height = card.rest) {
  return { x: side === 'left' ? 36 : side === 'right' ? width - 36 : width / 2, y: height / 2 };
}

/** The card's rectangle on screen. `up` means its rows open above the header, because there is no room below. */
export function layout(place, open, area, openHeight = 220) {
  const { dock } = place, side = dock === 'left' || dock === 'right';
  const width = side && !open ? card.tab.width : card.width, height = open ? openHeight : side ? card.tab.height : card.rest;
  const cx = place.u * area.width, cy = place.v * area.height, margin = dock ? card.fillet + 6 : card.inset;
  if (side) return { x: dock === 'left' ? 0 : area.width - width, y: clamp(cy - height / 2, margin, area.height - height - margin), width, height, up: false };
  const x = clamp(cx - width / 2, margin, area.width - width - margin);
  if (dock) return { x, y: dock === 'top' ? 0 : area.height - height, width, height, up: dock === 'bottom' };
  const top = clamp(cy - card.rest / 2, margin, area.height - card.rest - margin), up = top + openHeight > area.height - margin && top + card.rest - openHeight >= margin;
  return { x, y: open ? (up ? top + card.rest - height : clamp(top, margin, area.height - height - margin)) : top, width, height, up };
}

/** The placement of a card resting at this rectangle. */
export function placeAt(rect, area, dock = null) {
  return { dock, u: clamp((rect.x + rect.width / 2) / area.width, 0, 1), v: clamp((rect.y + rect.height / 2) / area.height, 0, 1) };
}
/** A saved placement, or a calm spot at the lower right for a first run. */
export function readPlace(value) {
  const ok = n => typeof n === 'number' && Number.isFinite(n) && n >= 0 && n <= 1;
  return value && ok(value.u) && ok(value.v) && (value.dock === null || sides.includes(value.dock)) ? { dock: value.dock, u: value.u, v: value.v } : { dock: null, u: .82, v: .86 };
}

/** Continuous corners: a curve that starts early and eases in, matched to a circle of radius r at its middle. */
function corner(r, room) {
  const p = Math.max(.001, Math.min(1.28 * r, room)), q = clamp((4 - .41421356 * 8 * r / (Math.SQRT2 * p)) / 3, .4, .9);
  return { p, q };
}
/**
 * The outline as an SVG path. `held` runs from 0 (a loose card) to 1 (part of the edge): the corners on that
 * edge first straighten, then turn outward into a fillet that flows along it.
 */
export function outline({ x, y, width, height, radius = card.radius, held = 0 }, side = null, fillet = card.fillet) {
  const right = [1, 0], down = [0, 1], left = [-1, 0], up = [0, -1], room = Math.min(width, height) / 2, k = side ? clamp(held, 0, 1) : 0;
  // Each corner with the direction the pen arrives in, the direction it leaves in, and the edges it touches.
  const corners = [[x, y, up, right, 'left', 'top'], [x + width, y, right, down, 'top', 'right'], [x + width, y + height, down, left, 'right', 'bottom'], [x, y + height, left, up, 'bottom', 'left']];
  const n = value => +value.toFixed(2);
  const parts = corners.map(([cx, cy, a, b, arrives, leaves]) => {
    const flare = k > .5 && (side === arrives || side === leaves), touched = side === arrives || side === leaves;
    const { p, q } = flare ? corner(fillet * (2 * k - 1), fillet * 1.28) : corner(touched ? radius * (1 - 2 * k) : radius, room);
    const s1 = flare && side === arrives ? 1 : -1, s2 = flare && side === leaves ? -1 : 1, m = 1 - q;
    return { from: [cx + s1 * a[0] * p, cy + s1 * a[1] * p], c1: [cx + s1 * a[0] * p * m, cy + s1 * a[1] * p * m], c2: [cx + s2 * b[0] * p * m, cy + s2 * b[1] * p * m], to: [cx + s2 * b[0] * p, cy + s2 * b[1] * p] };
  });
  const at = point => point.map(n).join(' ');
  return parts.map((part, i) => `${i ? 'L' : 'M'}${at(part.from)}C${at(part.c1)} ${at(part.c2)} ${at(part.to)}`).join('') + 'Z';
}

/**
 * Motion for a set of numbers. The target moves at once and the difference springs away, so a card being
 * dragged stays exactly under the pointer while its shape is still settling.
 */
export class Glide {
  constructor(values, stiffness = 420, damping = 37) { this.target = { ...values }; this.rest = Object.fromEntries(Object.keys(values).map(key => [key, 0])); this.speed = { ...this.rest }; this.stiffness = stiffness; this.damping = damping; }
  /** Move to new values. Keys in `follow` jump with no spring of their own. */
  to(values, follow = []) {
    for (const [key, value] of Object.entries(values)) { if (!follow.includes(key)) this.rest[key] += this.target[key] - value; this.target[key] = value; }
  }
  settle() { for (const key of Object.keys(this.rest)) this.rest[key] = this.speed[key] = 0; }
  /** Advance by seconds; true while anything still moves. */
  step(seconds) {
    let moving = false;
    for (let left = Math.min(seconds, .1); left > 1e-6;) {
      const dt = Math.min(left, 1 / 240); left -= dt;
      for (const key of Object.keys(this.rest)) { this.speed[key] += (-this.stiffness * this.rest[key] - this.damping * this.speed[key]) * dt; this.rest[key] += this.speed[key] * dt; }
    }
    for (const key of Object.keys(this.rest)) { if (Math.abs(this.rest[key]) > .02 || Math.abs(this.speed[key]) > .5) moving = true; else this.rest[key] = this.speed[key] = 0; }
    return moving;
  }
  get now() { return Object.fromEntries(Object.keys(this.target).map(key => [key, this.target[key] + this.rest[key]])); }
}
