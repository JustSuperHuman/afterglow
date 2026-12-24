// The floating controls in their real window: playing, docking to every edge, clicks passing through the
// glass around them, and what they remember.
import assert from 'node:assert/strict';
import { mkdir, mkdtemp, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { addDancer, control, findWindow, loadSong, openApp } from './app-windows.mjs';

await mkdir('artifacts/controller', { recursive: true });
const profile = await mkdtemp(path.join(tmpdir(), 'afterglow-controls-')), errors = [], checks = [];
let { app, page } = await openApp({ view: null, errors, profile });
const controlsWindow = async () => { const panel = await findWindow(app, 'controls'); panel.on('pageerror', error => errors.push(error.message)); await panel.waitForFunction(() => document.querySelector('.hud')?.hasAttribute('data-ready')); return panel; };
try {
  let panel = await controlsWindow();
  assert.equal(await page.evaluate(() => window.__afterglow.stage.overlayMode), true, 'The dancer starts on the desktop');
  const glass = await app.evaluate(({ BrowserWindow, screen }) => { const w = BrowserWindow.getAllWindows().find(w => w.webContents.getURL().includes('controls=1')), b = w.getBounds(); return { bounds: b, area: screen.getDisplayMatching(b).workArea, top: w.isAlwaysOnTop(), windows: BrowserWindow.getAllWindows().length }; });
  assert.deepEqual(glass.bounds, glass.area); assert.ok(glass.top); assert.equal(glass.windows, 2, 'Only the dancer and the controls are open');
  const { width: W, height: H } = glass.area;
  // The app follows the real cursor too: park it in a corner until the clicks-pass-through part moves it on purpose.
  await app.evaluate(({ screen }, area) => { globalThis.point = { x: area.x + 5, y: area.y + 5 }; globalThis.realPoint = screen.getCursorScreenPoint; screen.getCursorScreenPoint = () => globalThis.point; }, glass.area);
  checks.push('Afterglow opens as a desktop dancer with floating controls, and nothing else');

  await loadSong(page, 'tNHXDNaNqsU');
  await panel.waitForFunction(() => document.querySelector('#hud-title').textContent === 'Take Me (To The Moon)' && !document.querySelector('.hud').hasAttribute('data-busy') && document.querySelector('#hud-play').getAttribute('aria-label') === 'Play');
  const rect = () => panel.evaluate(() => window.__controls.rect()), state = () => panel.evaluate(() => ({ place: window.__controls.getPlace(), open: window.__controls.isOpen(), dock: document.querySelector('.hud').dataset.dock ?? '' }));
  const settle = async () => { let last = ''; for (let i = 0; i < 60; i++) { await panel.waitForTimeout(60); const now = JSON.stringify(await rect()); if (now === last) return JSON.parse(now); last = now; } throw new Error('The controls never came to rest'); };
  const hover = async on => { await panel.evaluate(on => window.__controls.hover(on), on); await panel.waitForTimeout(on ? 200 : 750); return settle(); };
  const click = id => panel.evaluate(id => document.querySelector(id).click(), id);
  await click('#hud-play'); await page.waitForFunction(() => window.__afterglow.audio.playing && window.__afterglow.audio.time > .3); await panel.waitForFunction(() => document.querySelector('#hud-play').getAttribute('aria-label') === 'Pause');
  const second = await addDancer(app, page); second.on('pageerror', error => errors.push(error.message)); await second.waitForFunction(() => window.__afterglow.getAnalysis());
  await click('#hud-play'); await page.waitForFunction(() => !window.__afterglow.audio.playing);
  await panel.evaluate(() => { const seek = document.querySelector('#hud-seek'); seek.value = '73.25'; seek.dispatchEvent(new Event('input')); seek.dispatchEvent(new Event('change')); });
  await page.waitForFunction(() => window.__afterglow.audio.time === 73.25); await second.waitForFunction(() => window.__afterglow.getTime() === 73.25); await panel.waitForFunction(() => document.querySelector('#hud-time').textContent === '1:13');
  await panel.evaluate(() => { const volume = document.querySelector('#hud-volume'); volume.value = '34'; volume.dispatchEvent(new Event('input')); }); await page.waitForFunction(() => window.__afterglow.control('#volume').value === '34');
  const plan = () => page.evaluate(() => JSON.stringify(window.__afterglow.getAnalysis().choreography.map(s => s.motion))), before = await plan(); await click('#hud-take'); await page.waitForTimeout(300); assert.notEqual(await plan(), before);
  await click('#hud-previous'); await page.waitForFunction(() => window.__afterglow.audio.time < .2);
  const upNext = await page.evaluate(() => { const { songs } = window.__afterglow, id = songs.step(1); return songs.songs.find(song => song.id === id); });
  await click('#hud-next'); await page.waitForFunction(id => window.__afterglow.songs.current === id && window.__afterglow.audio.playing, upNext.id, { timeout: 40000 }); await panel.waitForFunction(() => document.querySelector('#hud-play').getAttribute('aria-label') === 'Pause'); await click('#hud-play'); await page.waitForFunction(() => !window.__afterglow.audio.playing);
  await panel.waitForFunction(name => document.querySelector('#hud-title').textContent === name, upNext.name);
  checks.push('Play, pause, seek, volume, previous, next and new take act on the one song both dancers follow');

  await click('#hud-lock'); for (const dancer of [page, second]) await dancer.waitForFunction(() => document.documentElement.classList.contains('dancer-locked'));
  await panel.waitForFunction(() => document.querySelector('#hud-lock').getAttribute('aria-pressed') === 'true'); await click('#hud-lock'); for (const dancer of [page, second]) await dancer.waitForFunction(() => !document.documentElement.classList.contains('dancer-locked'));
  await click('#hud-view'); await page.waitForFunction(() => !window.__afterglow.stage.overlayMode); await click('#hud-view'); await page.waitForFunction(() => window.__afterglow.stage.overlayMode);
  await click('#hud-settings'); const settings = await findWindow(app, 'settings'); await settings.locator('.settings').waitFor();
  await click('#hud-dancer'); await settings.locator('#pane-dancer').waitFor({ state: 'visible' }); await control(page, '#second-dancer').uncheck();
  checks.push('Lock, stage and settings all work from the card, and the dancer’s picture opens the gallery');

  // Commands are checked where they arrive, not only where they are sent.
  await panel.evaluate(() => window.desktop.controllerCommand({ action: 'seek', value: -99 })); await page.waitForFunction(() => window.__afterglow.audio.time === 0);
  for (const bad of [{ action: 'seek', value: null }, { action: 'explode' }, { action: 'settings', value: 'nowhere' }]) assert.ok(await panel.evaluate(bad => window.desktop.controllerCommand(bad).then(() => false, () => true), bad), JSON.stringify(bad));
  assert.ok(await page.evaluate(() => window.desktop.controllerCommand({ action: 'toggle' }).then(() => false, () => true)), 'Only the controls may send commands');
  checks.push('Out-of-range positions are limited, and unknown commands or senders are refused');

  // Docking, dragged by hand to each edge. Somebody may be using this computer: only the simulated pointer counts.
  await panel.evaluate(() => { for (const type of ['pointermove', 'pointerover', 'pointerout', 'pointerenter', 'pointerleave', 'mousemove']) window.addEventListener(type, event => { const [x, y] = window.__pointer ?? [0, 0]; if (Math.hypot(event.clientX - x, event.clientY - y) > 2) event.stopImmediatePropagation(); }, true); });
  let hand = { x: 0, y: 0 }; const carry = async (x, y, steps = 1) => { const from = hand; for (let i = 1; i <= steps; i++) { hand = { x: from.x + (x - from.x) * i / steps, y: from.y + (y - from.y) * i / steps }; await panel.evaluate(point => { window.__pointer = point; }, [hand.x, hand.y]); await panel.mouse.move(hand.x, hand.y); } };
  const drag = async (x, y) => {
    const from = await rect(), side = (await state()).dock, start = side === 'left' || side === 'right' ? { x: from.x + from.width / 2, y: from.y + 16 } : { x: from.x + 140, y: from.y + 30 };
    await carry(start.x, start.y); await panel.mouse.down(); await carry(start.x + 8, start.y + 8, 2); await carry(x, y, 14); await panel.mouse.up(); await carry(W / 2, H / 2 + 300); await hover(false); return settle();
  };
  const shots = {};
  for (const [side, x, y] of [['right', W - 3, 420], ['left', 4, 640], ['top', W / 2, 3], ['bottom', W / 2 - 300, H - 3]]) {
    const at = await drag(x, y), now = await state(); assert.equal(now.dock, side, `${side}: ${JSON.stringify(now)}`);
    const gap = { left: at.x, right: W - at.x - at.width, top: at.y, bottom: H - at.y - at.height }[side]; assert.ok(Math.abs(gap) < .6, `${side} leaves a gap of ${gap}`);
    assert.ok(side === 'left' || side === 'right' ? at.width < 70 && at.height > 120 : at.height < 80 && at.width > 280, JSON.stringify(at));
    // The drawing is one smooth outline that curves out onto the edge itself.
    const shape = await panel.evaluate(() => { const path = document.querySelector('.hud path'); return { arcs: (path.getAttribute('d').match(/[ACQ]/gi) ?? []).length, box: (({ x, y, width, height }) => ({ x, y, width, height }))(path.getBBox()) }; });
    assert.ok(shape.arcs >= 4, `${side}: ${shape.arcs} curves`); assert.ok(side === 'left' || side === 'right' ? shape.box.height > at.height + 20 : shape.box.width > at.width + 20, `${side} has no fillets: ${JSON.stringify(shape)}`);
    const clip = { x: Math.max(0, Math.min(W - 420, at.x + at.width / 2 - 210)), y: Math.max(0, Math.min(H - 300, at.y + at.height / 2 - 150)), width: 420, height: 300 }; await panel.screenshot({ path: `artifacts/controller/dock-${side}.png`, clip, omitBackground: true });
    if (side === 'top' || side === 'bottom') { const open = await hover(true); assert.ok(open.height > 180 && open.y >= -.6 && open.y + open.height <= H + .6, JSON.stringify(open)); assert.equal((await state()).open, true); await hover(false); }
    else { await click('#hud-tab-open').catch(() => {}); }
    shots[side] = at;
  }
  const loose = await drag(W / 2 + 200, H / 2); assert.equal((await state()).dock, ''); assert.ok(Math.abs(loose.width - 316) < 1 && Math.abs(loose.height - 64) < 1);
  const opened = await hover(true); assert.ok(opened.height > 180); const closed = await hover(false); assert.ok(Math.abs(closed.height - 64) < 1); assert.ok(Math.abs(closed.y - loose.y) < 1);
  checks.push('Dragged to any edge the controls melt into it with rounded corners and no gap; pulled away they float again');

  // The glass around the card never takes a click meant for something else.
  await app.evaluate(({ BrowserWindow, screen }) => { const w = BrowserWindow.getAllWindows().find(w => w.webContents.getURL().includes('controls=1')); globalThis.ignores = []; w.setIgnoreMouseEvents = value => { globalThis.ignores.push(value); }; });
  const passes = async point => { await app.evaluate((_, point) => { globalThis.point = point; }, point); await panel.waitForTimeout(120); return app.evaluate(() => globalThis.ignores.at(-1)); };
  const card = await rect(), inside = { x: Math.round(glass.area.x + card.x + 60), y: Math.round(glass.area.y + card.y + 30) };
  assert.equal(await passes(inside), false); assert.equal(await passes({ x: inside.x - 300, y: inside.y }), true); assert.equal(await passes(inside), false);
  await app.evaluate(({ screen }) => { screen.getCursorScreenPoint = globalThis.realPoint; });
  checks.push('Only the card takes clicks; everything around it goes to the app behind');

  // A dock set from the menu is there again next time.
  await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().find(w => w.webContents.getURL().includes('controls=1')).webContents.send('controls-dock', 'right')); await settle(); await panel.waitForTimeout(200);
  const docked = await rect(); await app.close(); ({ app, page } = await openApp({ view: null, errors, profile })); panel = await controlsWindow(); await panel.waitForTimeout(400);
  assert.equal((await state()).dock, 'right'); const again = await rect(); assert.ok(Math.abs(again.x - docked.x) < 1 && Math.abs(again.y - docked.y) < 1, JSON.stringify({ docked, again }));
  checks.push('The controls come back where they were left');
  assert.deepEqual(errors, []); await writeFile('artifacts/controller/verification.json', JSON.stringify({ checks, glass, shots, errors }, null, 2)); console.log(JSON.stringify({ checks, errors }, null, 2));
} finally { await app.close(); }
