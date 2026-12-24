// Put one file in an S3 bucket (AWS S3, Tigris, R2, MinIO) and print the public address it is read from.
//   bun --env-file=<file with the keys> scripts/mocap/s3-put.mjs <file> --bucket <name> --key <path/in/bucket.mp4>
//        [--public https://<base the bucket is read from>] [--cache "public, max-age=86400"]
// Keys and endpoint come from the environment as for exercise-web-publish.mjs and are never printed.
// After the upload the address is fetched the way a visitor would, and its size checked against the file.
import { createHash, createHmac } from 'node:crypto';
import { readFileSync } from 'node:fs';
import path from 'node:path';

const flag = (name, fallback) => { const i = process.argv.indexOf(`--${name}`); return i > 0 ? process.argv[i + 1] : fallback; };
const env = (...names) => names.map(name => process.env[name]?.trim()).find(Boolean);
const file = process.argv[2], bucket = flag('bucket', env('S3_BUCKET', 'BUCKET_NAME')), key = flag('key', '').replace(/^\/+/, '');
const accessKey = env('TIGRIS_ACCESS_KEY_ID', 'S3_ACCESS_KEY_ID', 'AWS_ACCESS_KEY_ID'), secretKey = env('TIGRIS_SECRET_ACCESS_KEY', 'S3_SECRET_ACCESS_KEY', 'AWS_SECRET_ACCESS_KEY');
const region = env('S3_REGION', 'AWS_REGION') ?? 'auto';
const endpoint = new URL(env('TIGRIS_ENDPOINT', 'S3_ENDPOINT', 'AWS_ENDPOINT_URL_S3', 'AWS_ENDPOINT_URL') ?? `https://s3.${region === 'auto' ? 'us-east-1' : region}.amazonaws.com`);
if (!file || !bucket || !key) { console.error('usage: s3-put.mjs <file> --bucket <name> --key <path/in/bucket>'); process.exit(1); }
if (!accessKey || !secretKey) { console.error('No keys in the environment: run with --env-file=<file that sets the keys>.'); process.exit(1); }
const tigris = /(^|\.)t3\.storage\.dev$|(^|\.)storage\.tigris\.dev$/.test(endpoint.hostname);
const open = (flag('public', env('S3_PUBLIC_URL')) ?? (tigris ? `https://${bucket}.t3.tigrisfiles.io` : `https://${bucket}.s3.${region}.amazonaws.com`)).replace(/\/+$/, '');
const types = { '.mp4': 'video/mp4', '.jpg': 'image/jpeg', '.png': 'image/png', '.html': 'text/html; charset=utf-8', '.json': 'application/json', '.glb': 'model/gltf-binary' };

const sha = bytes => createHash('sha256').update(bytes).digest('hex'), hmac = (k, text) => createHmac('sha256', k).update(text).digest();
async function call(method, body = Buffer.alloc(0), headers = {}) {
  const encoded = [bucket, ...key.split('/')].map(part => encodeURIComponent(part).replace(/[!'()*]/g, c => `%${c.charCodeAt(0).toString(16).toUpperCase()}`)).join('/');
  const stamp = new Date().toISOString().replace(/[-:]|\.\d{3}/g, ''), day = stamp.slice(0, 8), digest = sha(body);
  const all = { host: endpoint.host, 'x-amz-content-sha256': digest, 'x-amz-date': stamp, ...Object.fromEntries(Object.entries(headers).map(([name, value]) => [name.toLowerCase(), String(value).trim()])) };
  const names = Object.keys(all).sort(), scope = `${day}/${region}/s3/aws4_request`;
  const request = [method, `/${encoded}`, '', ...names.map(name => `${name}:${all[name]}`), '', names.join(';'), digest].join('\n');
  const signature = hmac(['s3', 'aws4_request'].reduce((k, part) => hmac(k, part), hmac(hmac(`AWS4${secretKey}`, day), region)), ['AWS4-HMAC-SHA256', stamp, scope, sha(request)].join('\n')).toString('hex');
  const { host, ...sent } = all;
  return fetch(`${endpoint.origin}/${encoded}`, { method, headers: { ...sent, authorization: `AWS4-HMAC-SHA256 Credential=${accessKey}/${scope}, SignedHeaders=${names.join(';')}, Signature=${signature}` }, body: method === 'PUT' ? body : undefined });
}

const body = readFileSync(file);
const response = await call('PUT', body, { 'content-type': types[path.extname(file).toLowerCase()] ?? 'application/octet-stream', 'cache-control': flag('cache', 'public, max-age=86400') });
if (!response.ok) { console.error(`${key}: the bucket answered ${response.status} ${(await response.text()).replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').slice(0, 200)}`); process.exit(1); }
const address = `${open}/${key.split('/').map(encodeURIComponent).join('/')}`;
const check = await fetch(address, { method: 'HEAD', cache: 'no-store' });
if (!check.ok || Number(check.headers.get('content-length')) !== body.length) { console.error(`uploaded, but ${address} answers ${check.status} with ${check.headers.get('content-length')} bytes (sent ${body.length})`); process.exit(1); }
console.log(`sent ${(body.length / 1e6).toFixed(1)} MB as ${check.headers.get('content-type')}`);
console.log(address);
