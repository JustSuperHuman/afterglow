import { spawnSync } from 'node:child_process';
import { mkdirSync } from 'node:fs';
mkdirSync('assets/reference', { recursive: true }); mkdirSync('assets/public/audio', { recursive: true });
function run(bin, args) { const p = spawnSync(bin, args, { stdio: 'inherit', windowsHide: true }); if (p.error) throw p.error; if (p.status) process.exit(p.status); }
run('yt-dlp', ['--no-playlist', '--write-info-json', '-f', 'bv*[height<=720]+ba/b[height<=720]', '--merge-output-format', 'mp4', '-o', 'assets/reference/%(id)s.%(ext)s', 'https://www.youtube.com/watch?v=0ociyIXY5cA']);
run('ffmpeg', ['-hide_banner', '-y', '-i', 'assets/reference/0ociyIXY5cA.mp4', '-vn', '-c:a', 'aac', '-b:a', '160k', 'assets/public/audio/0ociyIXY5cA.m4a']);
console.log('Reference ready. Rebuild the desktop app to include the local test audio.');
