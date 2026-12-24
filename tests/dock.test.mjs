import test from 'node:test';
import assert from 'node:assert/strict';
import { card, dockFor, Glide, grabAfter, layout, outline, placeAt, reach, readPlace } from '../src/dock.mjs';

const area = { width: 1920, height: 1040 }, sides = ['left', 'right', 'top', 'bottom'];
const drag = (pointer, grab) => ({ x: pointer.x - grab.x, y: pointer.y - grab.y, width: card.width, height: card.rest });

test('every edge takes the card when it comes close, and the open screen does not', () => {
  const grab = { x: 158, y: 32 };
  assert.equal(dockFor({ x: 960, y: 500 }, drag({ x: 960, y: 500 }, grab), area), null);
  const close = { left: { x: 165, y: 500 }, right: { x: 1755, y: 500 }, top: { x: 960, y: 40 }, bottom: { x: 960, y: 1000 } };
  for (const side of sides) assert.equal(dockFor(close[side], drag(close[side], grab), area), side);
});

test('a held card stays held until it is pulled clear, and does not dock again as it leaves', () => {
  for (const side of sides) {
    const at = d => ({ x: side === 'left' ? d : side === 'right' ? area.width - d : 960, y: side === 'top' ? d : side === 'bottom' ? area.height - d : 500 });
    assert.equal(dockFor(at(reach.release - 1), drag(at(reach.release - 1), { x: 158, y: 32 }), area, side), side);
    const free = at(reach.release + 1);
    assert.equal(dockFor(free, drag(free, grabAfter(side)), area, null), null, `${side} takes the card straight back`);
  }
});

test('a held card slides round a corner to the next edge', () => {
  assert.equal(dockFor({ x: 60, y: 10 }, drag({ x: 60, y: 10 }, { x: 158, y: 32 }), area, 'left'), 'top');
});

test('the card always fits on the screen, open or resting, wherever it was left', () => {
  for (const screen of [area, { width: 1280, height: 680 }, { width: 3440, height: 1400 }]) for (const dock of [null, ...sides]) for (const u of [0, .5, 1]) for (const v of [0, .5, 1]) for (const open of [false, true]) {
    const r = layout({ dock, u, v }, open, screen, 236);
    assert.ok(r.x >= 0 && r.y >= 0 && r.x + r.width <= screen.width && r.y + r.height <= screen.height, JSON.stringify({ dock, u, v, open, r }));
    if (dock === 'left') assert.equal(r.x, 0); if (dock === 'right') assert.equal(r.x + r.width, screen.width);
    if (dock === 'top') assert.equal(r.y, 0); if (dock === 'bottom') assert.equal(r.y + r.height, screen.height);
  }
});

test('opening never moves the header out from under the pointer', () => {
  for (const place of [{ dock: null, u: .5, v: .2 }, { dock: null, u: .82, v: .97 }, { dock: 'top', u: .3, v: 0 }, { dock: 'bottom', u: .3, v: 1 }]) {
    const rest = layout(place, false, area, 236), open = layout(place, true, area, 236);
    assert.equal(rest.x, open.x); assert.equal(rest.up, open.up);
    assert.equal(open.up ? open.y + open.height : open.y, open.up ? rest.y + rest.height : rest.y);
  }
});

test('a placement survives being saved, and nonsense falls back to a visible spot', () => {
  const rect = layout({ dock: null, u: .4, v: .3 }, false, area), place = placeAt(rect, area);
  assert.ok(Math.abs(place.u - .4) < 1e-9 && Math.abs(place.v - .3) < 1e-9);
  assert.deepEqual(readPlace(JSON.parse(JSON.stringify(place))), place);
  for (const bad of [undefined, null, {}, { dock: 'middle', u: .5, v: .5 }, { dock: null, u: 4, v: .5 }, { dock: null, u: NaN, v: 0 }]) assert.deepEqual(readPlace(bad), { dock: null, u: .82, v: .86 });
});

test('the outline is one closed curve; a held edge is flush and flares along the screen', () => {
  const numbers = path => path.match(/-?\d+(\.\d+)?/g).map(Number), box = { x: 100, y: 100, width: 316, height: 64 };
  const loose = numbers(outline(box)); assert.equal(loose.length, 32);
  const xs = values => values.filter((_, i) => i % 2 === 0), ys = values => values.filter((_, i) => i % 2);
  assert.ok(Math.min(...xs(loose)) >= 100 && Math.max(...xs(loose)) <= 416 && Math.min(...ys(loose)) >= 100 && Math.max(...ys(loose)) <= 164);
  for (const side of sides) for (const held of [0, .25, .5, .75, 1]) assert.ok(numbers(outline({ ...box, held }, side)).every(Number.isFinite));
  const right = numbers(outline({ ...box, held: 1 }, 'right'));
  assert.equal(Math.max(...xs(right)), 416, 'nothing pokes past the edge');
  assert.ok(Math.min(...ys(right)) < 100 - card.fillet * .9 && Math.max(...ys(right)) > 164 + card.fillet * .9, 'the fillets run along the edge');
});

test('the outline changes smoothly as an edge takes hold', () => {
  const numbers = held => outline({ x: 0, y: 0, width: 58, height: 158, held }, 'left').match(/-?\d+(\.\d+)?/g).map(Number);
  let previous = numbers(0);
  for (let i = 1; i <= 200; i++) { const next = numbers(i / 200); next.forEach((value, j) => assert.ok(Math.abs(value - previous[j]) < 1.5, `jump of ${Math.abs(value - previous[j])} at ${i / 200}`)); previous = next; }
});

test('motion settles without wobbling, and a followed value never lags', () => {
  const glide = new Glide({ x: 0, width: 316 });
  glide.to({ x: 900, width: 58 }); let low = Infinity, time = 0;
  while (glide.step(1 / 60) && time < 2) { low = Math.min(low, glide.now.width); time += 1 / 60; }
  assert.ok(time < .6, `took ${time} s`); assert.ok(low > 58 - 6, `overshot to ${low}`); assert.equal(glide.now.x, 900);
  glide.to({ x: 700 }, ['x']); assert.equal(glide.now.x, 700);
});
