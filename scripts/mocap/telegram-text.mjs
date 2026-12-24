// Send a text message (a link, a note) to James's Telegram DM through the JustWatch bot, the same way the video
// sender does (the bot's token and the chat are read from JustWatch's own settings and never printed).
//   node scripts/mocap/telegram-text.mjs "<text>"
import fs from 'node:fs';
import path from 'node:path';
const text = process.argv.slice(2).join(' ').trim();
if (!text) { console.error('usage: node scripts/mocap/telegram-text.mjs "<text>"'); process.exit(1); }
const settings = fs.readFileSync(path.join(process.env.APPDATA, 'JustWatch', 'justwatch-config.json'), 'utf8'), telegram = settings.slice(settings.indexOf('"telegram"'));
const token = telegram.match(/"botToken"\s*:\s*"([^"]+)"/)?.[1], chat = telegram.match(/"chatId"\s*:\s*"?(-?\d+)"?/)?.[1];
if (!token || !chat) { console.error('JustWatch has no Telegram bot set up.'); process.exit(1); }
const response = await fetch(`https://api.telegram.org/bot${token}/sendMessage`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ chat_id: chat, text }) });
const result = await response.json();
console.log(result.ok ? `sent: message ${result.result.message_id}` : `failed: ${String(result.description ?? response.status).slice(0, 200)}`);
process.exit(result.ok ? 0 : 1);
