// Send an image (a review sheet, a screenshot) to James's Telegram DM through the JustWatch bot, like telegram-text.mjs
// (the bot's token and the chat are read from JustWatch's own settings and never printed). Telegram photos max 10 MB.
//   node scripts/mocap/telegram-photo.mjs <image.jpg|png> ["<caption>"]
import fs from 'node:fs';
import path from 'node:path';
const [file, ...rest] = process.argv.slice(2), caption = rest.join(' ').trim();
if (!file || !fs.existsSync(file)) { console.error('usage: node scripts/mocap/telegram-photo.mjs <image> ["<caption>"]'); process.exit(1); }
const settings = fs.readFileSync(path.join(process.env.APPDATA, 'JustWatch', 'justwatch-config.json'), 'utf8'), telegram = settings.slice(settings.indexOf('"telegram"'));
const token = telegram.match(/"botToken"\s*:\s*"([^"]+)"/)?.[1], chat = telegram.match(/"chatId"\s*:\s*"?(-?\d+)"?/)?.[1];
if (!token || !chat) { console.error('JustWatch has no Telegram bot set up.'); process.exit(1); }
const form = new FormData();
form.append('chat_id', chat);
if (caption) form.append('caption', caption.slice(0, 1024));
form.append('photo', new Blob([fs.readFileSync(file)]), path.basename(file));
const response = await fetch(`https://api.telegram.org/bot${token}/sendPhoto`, { method: 'POST', body: form });
const result = await response.json();
console.log(result.ok ? `sent: message ${result.result.message_id}` : `failed: ${String(result.description ?? response.status).slice(0, 200)}`);
process.exit(result.ok ? 0 : 1);
