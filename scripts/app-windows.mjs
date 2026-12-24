// The desktop app's windows, for the checks: the dancer's own window, the floating controls and the settings.
import { _electron as electron } from 'playwright';
import { existsSync } from 'node:fs';

/** The demo songs that are installed. */
export const demoTracks = ['0ociyIXY5cA', 'FNbh2mRdyUs', 'tNHXDNaNqsU'].filter(id => existsSync(`assets/public/audio/${id}.m4a`));

const kind = async page => page.evaluate(() => window.__controls ? 'controls' : new URLSearchParams(location.search).get('dancer') === '2' ? 'second' : window.__afterglow ? 'dancer' : document.querySelector('.settings') ? 'settings' : '').catch(() => '');
export async function findWindow(app, wanted, timeout = 60000) {
  for (const end = Date.now() + timeout; Date.now() < end; await new Promise(done => setTimeout(done, 80))) for (const page of app.windows()) if (!page.isClosed() && await kind(page) === wanted) return page;
  throw new Error(`The ${wanted} window did not open`);
}
/** Start the app on a throwaway profile and wait for a dancer. `view` moves them on stage unless a check wants the default. */
export async function openApp({ view = 'stage', args = [], env = {}, errors = [], profile } = {}) {
  const clean = { ...process.env, ...env, ...(profile ? { AFTERGLOW_VERIFY_PROFILE: profile } : {}) }; delete clean.ELECTRON_RUN_AS_NODE;
  const app = await electron.launch({ args: ['.', '--verify', ...args], env: clean, timeout: 60000 });
  const page = await findWindow(app, 'dancer');
  page.on('pageerror', error => errors.push(error.message)); page.on('console', message => { if (message.type() === 'error') errors.push(message.text()); });
  await page.waitForFunction(() => window.__afterglow?.stage?.model, null, { timeout: 60000 }); await page.evaluate(() => window.__afterglow.stage.ready);
  if (view) await setView(page, view);
  return { app, page, errors };
}
export async function setView(page, view) {
  await page.evaluate(desktop => window.desktop.setOverlay(desktop), view === 'desktop');
  await page.waitForFunction(desktop => window.__afterglow.stage.overlayMode === desktop, view === 'desktop');
}
/** The settings window, open on a page of it. */
export async function openSettings(app, page, pane) {
  await page.evaluate(pane => window.__afterglow.openSettings(pane), pane); const settings = await findWindow(app, 'settings');
  if (pane) await settings.locator(`#pane-${pane}`).waitFor({ state: 'visible' }); return settings;
}
/** Load a demo song without playing it, and wait for its plan. */
export async function loadSong(page, id = '0ociyIXY5cA') {
  await page.evaluate(id => window.__afterglow.loadSong(id), id);
  await page.waitForFunction(() => window.__afterglow.getAnalysis()?.choreography?.length && !window.__afterglow.isLive(), null, { timeout: 90000 });
}
/** A control of the settings wherever they are, open or not, worked through its own handlers. */
export function control(page, selector) {
  const run = (work, value) => page.evaluate(({ selector, work, value }) => {
    const el = window.__afterglow.control(selector), fire = name => el.dispatchEvent(new Event(name, { bubbles: true }));
    if (work === 'count') return window.__afterglow.settings.root.querySelectorAll(selector).length;
    if (!el) throw new Error(`No control ${selector}`);
    if (work === 'click') return el.click();
    if (work === 'check') { if (el.checked !== value) el.click(); return; }
    if (work === 'set') { if (el.tagName === 'SELECT' && ![...el.options].some(o => o.value === value)) throw new Error(`${selector} has no ${value}`); el.value = value; fire('input'); fire('change'); return; }
    return work === 'text' ? el.textContent : work === 'attribute' ? el.getAttribute(value) : el[work];
  }, { selector, work, value });
  return { click: () => run('click'), check: () => run('check', true), uncheck: () => run('check', false), selectOption: value => run('set', String(value)), fill: value => run('set', String(value)), count: () => run('count'),
    isChecked: () => run('checked'), isDisabled: () => run('disabled'), inputValue: () => run('value'), textContent: () => run('text'), getAttribute: name => run('attribute', name) };
}
/** The dancer's window once somebody is dancing in it, on stage unless a check wants the desktop. */
export async function dancerWindow(app, view = 'stage') {
  const page = await findWindow(app, 'dancer');
  await page.waitForFunction(() => window.__afterglow?.stage?.model, null, { timeout: 60000 }); await page.evaluate(() => window.__afterglow.stage.ready);
  if (view) await setView(page, view); return page;
}
/** Bring in the second desktop dancer and wait until they are dancing. */
export async function addDancer(app, page, character) {
  if (character) await control(page, '#second-character').selectOption(character);
  await control(page, '#second-dancer').check(); const second = await findWindow(app, 'second');
  await second.waitForFunction(character => window.__afterglow?.stage?.model && (!character || window.__afterglow.stage.characterId === character), character, { timeout: 60000 }); return second;
}
