// Publish the built exercise page to an S3 bucket (AWS S3 or anything that speaks its API: Tigris, R2, MinIO).
//   bun --env-file=<file with the keys> scripts/mocap/exercise-web-publish.mjs --bucket <name> [--prefix exercise-demo]
//        [--site artifacts/exercise-web/site] [--public https://<base the bucket is read from>] [--dry-run]
//   (node --env-file=... works the same.)
// Keys and endpoint come from the environment and are never printed: AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY (or
// TIGRIS_... or S3_...), AWS_ENDPOINT_URL_S3 (or TIGRIS_ENDPOINT, S3_ENDPOINT; AWS itself when unset) and AWS_REGION
// (or S3_REGION; `auto` when unset).
//
// Files whose names carry a hash of their content (models, clips, videos, the page's script) are uploaded once and may
// be kept by browsers for good; a publish skips the ones the bucket already has. index.html and manifest.json go last
// and are always checked again by browsers, so a visitor never gets a page that points at files not yet there.
// Text is stored gzipped. Prints the page's address.
import { createHash, createHmac } from 'node:crypto';
import { readFileSync, readdirSync, statSync } from 'node:fs';
import path from 'node:path';
import { gzipSync } from 'node:zlib';

const flag = (name, fallback) => { const i = process.argv.indexOf(`--${name}`); return i > 0 ? process.argv[i + 1] : fallback; };
const env = (...names) => names.map(name => process.env[name]?.trim()).find(Boolean);
const site = path.resolve(flag('site', 'artifacts/exercise-web/site')), bucket = flag('bucket', env('S3_BUCKET', 'BUCKET_NAME')), dry = process.argv.includes('--dry-run');
const prefix = (flag('prefix', env('S3_PREFIX') ?? 'exercise-demo')).replace(/^\/+|\/+$/g, '');
const accessKey = env('TIGRIS_ACCESS_KEY_ID', 'S3_ACCESS_KEY_ID', 'AWS_ACCESS_KEY_ID'), secretKey = env('TIGRIS_SECRET_ACCESS_KEY', 'S3_SECRET_ACCESS_KEY', 'AWS_SECRET_ACCESS_KEY');
const region = env('S3_REGION', 'AWS_REGION') ?? 'auto';
const endpoint = new URL(env('TIGRIS_ENDPOINT', 'S3_ENDPOINT', 'AWS_ENDPOINT_URL_S3', 'AWS_ENDPOINT_URL') ?? `https://s3.${region === 'auto' ? 'us-east-1' : region}.amazonaws.com`);
if (!bucket) { console.error('Which bucket? Pass --bucket <name> (or set S3_BUCKET).'); process.exit(1); }
if (!dry && (!accessKey || !secretKey)) { console.error('No keys in the environment. Run with --env-file=<file that sets AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY>.'); process.exit(1); }
if (endpoint.protocol !== 'https:') { console.error('The endpoint must be https.'); process.exit(1); }
const tigris = /(^|\.)t3\.storage\.dev$|(^|\.)storage\.tigris\.dev$/.test(endpoint.hostname);
const open = (flag('public', env('S3_PUBLIC_URL')) ?? (tigris ? `https://${bucket}.t3.tigrisfiles.io` : `https://${bucket}.s3.${region}.amazonaws.com`)).replace(/\/+$/, '');

const types = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8', '.json': 'application/json', '.glb': 'model/gltf-binary',
  '.mp4': 'video/mp4', '.woff2': 'font/woff2', '.clip': 'application/octet-stream', '.jpg': 'image/jpeg', '.png': 'image/png', '.svg': 'image/svg+xml' };
const zipped = new Set(['.html', '.js', '.css', '.json', '.clip', '.svg']), always = new Set(['index.html', 'manifest.json']);
const files = []; const walk = folder => { for (const name of readdirSync(folder)) { const file = path.join(folder, name); if (statSync(file).isDirectory()) walk(file); else files.push(path.relative(site, file).split(path.sep).join('/')); } };
walk(site); files.sort((a, b) => always.has(a) - always.has(b) || a.localeCompare(b));
if (!files.includes('index.html') || !files.includes('manifest.json')) { console.error(`${site} is not a built page: run scripts/mocap/exercise-web.mjs first.`); process.exit(1); }

const sha = bytes => createHash('sha256').update(bytes).digest('hex'), hmac = (key, text) => createHmac('sha256', key).update(text).digest();
/** One signed request (AWS Signature Version 4, path-style address). */
async function call(method, key, body = Buffer.alloc(0), headers = {}) {
  const encoded = [bucket, ...key.split('/')].map(part => encodeURIComponent(part).replace(/[!'()*]/g, c => `%${c.charCodeAt(0).toString(16).toUpperCase()}`)).join('/');
  const stamp = new Date().toISOString().replace(/[-:]|\.\d{3}/g, ''), day = stamp.slice(0, 8), digest = sha(body);
  const all = { host: endpoint.host, 'x-amz-content-sha256': digest, 'x-amz-date': stamp, ...Object.fromEntries(Object.entries(headers).map(([name, value]) => [name.toLowerCase(), String(value).trim()])) };
  const names = Object.keys(all).sort(), scope = `${day}/${region}/s3/aws4_request`;
  const request = [method, `/${encoded}`, '', ...names.map(name => `${name}:${all[name]}`), '', names.join(';'), digest].join('\n');
  const signature = hmac(['s3', 'aws4_request'].reduce((k, part) => hmac(k, part), hmac(hmac(`AWS4${secretKey}`, day), region)), ['AWS4-HMAC-SHA256', stamp, scope, sha(request)].join('\n')).toString('hex');
  const { host, ...sent } = all;
  return fetch(`${endpoint.origin}/${encoded}`, { method, headers: { ...sent, authorization: `AWS4-HMAC-SHA256 Credential=${accessKey}/${scope}, SignedHeaders=${names.join(';')}, Signature=${signature}` }, body: method === 'PUT' ? body : undefined });
}

let sent = 0, kept = 0, bytes = 0;
for (const file of files) {
  const key = `${prefix}/${file}`, ext = path.extname(file), raw = readFileSync(path.join(site, file)), body = zipped.has(ext) ? gzipSync(raw, { level: 9 }) : raw;
  const headers = { 'content-type': types[ext] ?? 'application/octet-stream', 'cache-control': always.has(file) ? 'no-cache' : 'public, max-age=31536000, immutable', ...(zipped.has(ext) ? { 'content-encoding': 'gzip' } : {}) };
  if (dry) { console.log(`would send ${key} (${(body.length / 1024).toFixed(0)} KB${zipped.has(ext) ? ' gzipped' : ''})`); bytes += body.length; continue; }
  if (!always.has(file) && (await call('HEAD', key)).status === 200) { kept++; continue; }      // its name is its content: already there
  const response = await call('PUT', key, body, headers);
  if (!response.ok) { console.error(`${key}: the bucket answered ${response.status} ${(await response.text()).replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').slice(0, 200)}`); process.exit(1); }
  sent++; bytes += body.length; console.log(`sent ${key} (${(body.length / 1024).toFixed(0)} KB)`);
}
const address = `${open}/${prefix}/index.html`;
if (dry) { console.log(`${files.length} files, ${(bytes / 1e6).toFixed(2)} MB, to ${bucket}/${prefix}/ at ${endpoint.host}; the page would be ${address}`); process.exit(0); }
// Read it back the way a visitor does.
const page = await fetch(address, { cache: 'no-store' }), manifest = await fetch(`${open}/${prefix}/manifest.json`, { cache: 'no-store' });
if (!page.ok || !/text\/html/.test(page.headers.get('content-type') ?? '') || !manifest.ok) { console.error(`uploaded, but ${address} answers ${page.status} (${page.headers.get('content-type')}): is the bucket readable by the public?`); process.exit(1); }
const first = (await manifest.json()).exercises[0], model = await fetch(`${open}/${prefix}/${first.model}`, { method: 'HEAD' });
if (!model.ok) { console.error(`uploaded, but ${first.model} answers ${model.status}`); process.exit(1); }
console.log(`published: ${sent} sent (${(bytes / 1e6).toFixed(2)} MB), ${kept} already there`);
console.log(address);
