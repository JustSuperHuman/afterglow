// Stills of a Color dancer in the app's own stage: node scripts/color_best/web.mjs <who> <app folder> <out folder> [times]
import { _electron as electron } from 'playwright';
import { mkdir, writeFile } from 'node:fs/promises';
const [who, folder, out, t = '12,24,47,70'] = process.argv.slice(2), times = t.split(',').map(Number);
await mkdir(out, { recursive: true });
const env = { ...process.env }; delete env.ELECTRON_RUN_AS_NODE;
const app = await electron.launch({ args: [folder, '--verify'], env, cwd: folder, timeout: 60000 }), errors = [];
try {
  const page = await app.firstWindow();
  page.on('pageerror', e => errors.push(e.message)); page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  await page.waitForFunction(() => window.__afterglow?.stage?.model); await page.evaluate(() => window.__afterglow.stage.ready);
  await page.locator('#demo').click();
  await page.waitForFunction(() => !window.__afterglow.isLive() && window.__afterglow.audio.duration > 70 && !!window.__afterglow.getAnalysis(), null, { timeout: 120000 });
  const load = await page.evaluate(async id => { const a = performance.now(); const ok = await window.__afterglow.stage.loadCharacter(id); return { ok, ms: Math.round(performance.now() - a) }; }, who);
  console.log(who, JSON.stringify(load));
  for (const time of times) for (const view of ['front', 'side', 'back', 'close']) {
    const r = await page.evaluate(([time, view]) => {
      const { stage, getAnalysis, sampleAt } = window.__afterglow; stage.setRecording(true); stage.render(time, sampleAt(getAnalysis(), time));
      const at = n => { const o = stage.model.getObjectByName(n); return o.getWorldPosition(o.position.clone()); };
      const head = at('Head'), chest = at('Spine2'), hips = at('Hips'), foot = at('LeftFoot'), tall = at('Neck').distanceTo(hips) / .5;   // about 1 per metre
      const target = view === 'close' ? chest : hips, yaw = { front: 0, side: Math.PI / 2, back: Math.PI, close: .35 }[view], far = (view === 'close' ? 1.9 : 4.3) * tall;
      const offset = target.clone().set(Math.sin(yaw), .08, Math.cos(yaw)).multiplyScalar(far).applyQuaternion(stage.performer.getWorldQuaternion(stage.camera.quaternion.clone()));
      const c = stage.camera.clone(); c.fov = 30; c.near = .01; c.aspect = stage.renderer.domElement.width / stage.renderer.domElement.height; c.position.copy(target).add(offset); c.lookAt(target); c.updateProjectionMatrix(); c.updateMatrixWorld();
      stage.portrait(c); return { tall, info: { hips: hips.toArray(), neck: at('Neck').toArray(), head: head.toArray(), perf: stage.performer.scale.toArray(), model: stage.model.scale.toArray(), cam: stage.camera.position.toArray(), c: c.position.toArray(), far: c.far, fov: stage.camera.fov, size: [stage.renderer.domElement.width, stage.renderer.domElement.height], vis: stage.model.visible && stage.performer.visible }, data: stage.renderer.domElement.toDataURL('image/png') };
    }, [time, view]);
    if (time === times[0]) console.log(view, JSON.stringify(r.info));
    await writeFile(`${out}/${who}-${time}-${view}.png`, Buffer.from(r.data.split(',')[1], 'base64'));
  }
  const fps = await page.evaluate(() => new Promise(done => { let n = 0; const a = performance.now(); const f = () => { n++; performance.now() - a > 4000 ? done(n / 4) : requestAnimationFrame(f); }; requestAnimationFrame(f); }));
  console.log('frames per second', fps, 'errors', errors.length, errors.slice(0, 4));
} finally { await app.close(); }
