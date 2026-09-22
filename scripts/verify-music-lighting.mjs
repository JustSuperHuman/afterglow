import { _electron as electron } from 'playwright';
import { copyFile, mkdtemp, writeFile, rename, rm } from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import assert from 'node:assert/strict';

const temp = await mkdtemp(path.join(os.tmpdir(), 'afterglow-music-verify-'));
const env = { ...process.env, AFTERGLOW_VERIFY_MUSIC_DIR: temp }; delete env.ELECTRON_RUN_AS_NODE;
const app = await electron.launch({ args: ['.', '--verify'], env });
const errors = [], songs = [], lighting = [];
try {
  const page = await app.firstWindow();
  page.on('pageerror', e => errors.push(e.message));
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  await page.waitForFunction(() => window.__afterglow?.stage?.model, null, { timeout: 90000 });
  await page.evaluate(() => window.__afterglow.stage.ready);
  await page.waitForFunction(() => document.querySelector('#music-library-status')?.textContent.startsWith('0 folder'));
  await app.evaluate(({ shell }) => { shell.openPath = async folder => { globalThis.openedMusicFolder = folder; return ''; }; });
  await page.locator('#music-folder').click();
  assert.equal(await app.evaluate(() => globalThis.openedMusicFolder), temp);
  for (const filename of ['Star Monster - Crazy Brain.mp3', 'Kesha - Blow (Cirkut Remix).mp3']) {
    await copyFile(path.join('assets/MP3s', filename), path.join(temp, filename));
    await page.waitForFunction(id => Array.from(document.querySelector('#demo-track').options).some(o => o.value === `local:${id}`), filename, { timeout: 10000 });
    await page.locator('#demo-track').selectOption(`local:${filename}`); await page.locator('#demo').click();
    const name = filename.replace(/\.mp3$/, '');
    await page.waitForFunction(name => window.__afterglow.getTrackName() === name && document.querySelector('#loading').classList.contains('hidden'), name, { timeout: 90000 });
    const info = await page.evaluate(() => { const { audio, getAnalysis } = window.__afterglow; const a = getAnalysis(); return { duration: audio.duration, bpm: a.bpm, choreography: a.choreography.length }; });
    assert.ok(info.duration > 150 && info.duration < 250); assert.ok(info.choreography > 10);
    songs.push({ filename, ...info });
  }
  await page.locator('#play').click(); await page.waitForFunction(() => window.__afterglow.audio.time > .5);
  await copyFile('assets/MP3s/Star Monster - Crazy Brain.mp3', path.join(temp, 'A new song.mp3'));
  await page.waitForFunction(() => Array.from(document.querySelector('#demo-track').options).some(o => o.value === 'local:A new song.mp3'), null, { timeout: 10000 });
  assert.equal(await page.evaluate(() => window.__afterglow.audio.playing), true);
  assert.equal(await page.locator('#demo-track').inputValue(), 'local:Kesha - Blow (Cirkut Remix).mp3');
  await page.locator('#play').click();
  await rename(path.join(temp, 'A new song.mp3'), path.join(temp, 'Renamed song.mp3'));
  await page.waitForFunction(() => Array.from(document.querySelector('#demo-track').options).some(o => o.value === 'local:Renamed song.mp3'), null, { timeout: 10000 });
  await writeFile(path.join(temp, 'Broken.mp3'), 'This is not audio');
  await page.waitForFunction(() => Array.from(document.querySelector('#demo-track').options).some(o => o.value === 'local:Broken.mp3'), null, { timeout: 10000 });
  await page.locator('#demo-track').selectOption('local:Broken.mp3'); await page.locator('#demo').click();
  await page.waitForFunction(() => /decode|audio|format/i.test(document.querySelector('#toast').textContent) && document.querySelector('#loading').classList.contains('hidden'));
  assert.equal(await page.evaluate(() => window.__afterglow.getTrackName()), 'Kesha - Blow (Cirkut Remix)');
  for (const character of ['debbie', 'leon']) {
    await page.evaluate(id => window.__afterglow.stage.loadCharacter(id), character);
    const result = await page.evaluate(() => {
      const { stage, getAnalysis, sampleAt } = window.__afterglow;
      stage.settings.quality = 'balanced'; stage.resize(); stage.settings.camera = 'locked'; stage.settings.bloom = 0;
      const grab = (level, visible) => {
        stage.settings.modelLighting = level; stage.settings.layers.dancer = visible;
        stage.render(70, sampleAt(getAnalysis(), 70));
        const canvas = document.createElement('canvas'); canvas.width = stage.renderer.domElement.width; canvas.height = stage.renderer.domElement.height;
        const ctx = canvas.getContext('2d'); ctx.drawImage(stage.renderer.domElement, 0, 0);
        return ctx.getImageData(0, 0, canvas.width, canvas.height).data;
      };
      const background = grab(1, false), backgroundBright = grab(2, false);
      const normal = grab(1, true), bright = grab(2, true);
      let backgroundDifference = 0, darker = 0, normalSum = 0, brightSum = 0, pixels = 0;
      for (let i = 0; i < normal.length; i += 4) {
        backgroundDifference = Math.max(backgroundDifference, Math.abs(background[i] - backgroundBright[i]), Math.abs(background[i+1] - backgroundBright[i+1]), Math.abs(background[i+2] - backgroundBright[i+2]));
        const difference = Math.abs(normal[i] - background[i]) + Math.abs(normal[i+1] - background[i+1]) + Math.abs(normal[i+2] - background[i+2]);
        if (difference > 30) {
          const a = normal[i] + normal[i+1] + normal[i+2], b = bright[i] + bright[i+1] + bright[i+2];
          normalSum += a; brightSum += b; pixels++; if (b < a - 3) darker++;
        }
      }
      return { pixels, normal: normalSum / pixels, bright: brightSum / pixels, backgroundDifference, darker };
    });
    lighting.push({ character, ...result });
    console.log(JSON.stringify({ character, ...result }));
    assert.ok(result.pixels > 1000); assert.ok(result.bright > result.normal * 1.02, `${character}: model must visibly brighten`);
    assert.equal(result.backgroundDifference, 0, 'Scene lighting must remain identical');
  }
  // The visible control, persistence, and second renderer use the same value.
  await page.evaluate(() => { const input = document.querySelector('#model-lighting'); input.value = '150'; input.dispatchEvent(new Event('input', { bubbles: true })); });
  assert.equal(await page.evaluate(() => window.__afterglow.stage.settings.modelLighting), 1.5);
  const opened = app.waitForEvent('window');
  await page.evaluate(() => window.desktop.addDancer());
  const companion = await opened;
  await companion.waitForFunction(() => window.__afterglow?.stage?.settings.modelLighting === 1.5 && window.__afterglow.stage.model, null, { timeout: 90000 });
  await page.evaluate(() => window.desktop.removeDancer());
  await page.evaluate(() => window.desktop.setOverlay(false));
  await page.locator('#demo-track').selectOption('local:Star Monster - Crazy Brain.mp3');
  await page.reload();
  await page.waitForFunction(() => window.__afterglow?.stage?.model && document.querySelector('#demo-track').value === 'local:Star Monster - Crazy Brain.mp3', null, { timeout: 90000 });
  assert.equal(await page.evaluate(() => window.__afterglow.stage.settings.modelLighting), 1.5);
  await page.getByRole('tab', { name: 'Motion', exact: true }).click();
  await page.screenshot({ path: 'artifacts/music-lighting-studio.png', fullPage: true });
  await writeFile('artifacts/music-lighting-verification.json', JSON.stringify({ songs, lighting, folderLiveUpdates: true, persistence: true, secondDancer: true, errors }, null, 2));
  console.log(JSON.stringify({ songs, lighting, errors }));
  assert.deepEqual(errors, []);
} finally {
  await app.close();
  assert.ok(temp.startsWith(path.join(os.tmpdir(), 'afterglow-music-verify-')));
  await rm(temp, { recursive: true, force: true });
}
