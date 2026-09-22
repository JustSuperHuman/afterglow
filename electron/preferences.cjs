const { app, screen } = require('electron');
const fs = require('node:fs');
const path = require('node:path');
const filename = () => path.join(app.getPath('userData'), 'preferences-v1.json');
function read(key) { try { return JSON.parse(fs.readFileSync(filename(), 'utf8'))?.[key]; } catch { return undefined; } }
function write(key, value) {
  try {
    let current; try { current = JSON.parse(fs.readFileSync(filename(), 'utf8')); } catch { current = {}; }
    if (!current || typeof current !== 'object' || Array.isArray(current)) current = {};
    const contents = JSON.stringify({ ...current, [key]: value });
    if (fs.existsSync(filename()) && fs.readFileSync(filename(), 'utf8') === contents) return;
    fs.mkdirSync(path.dirname(filename()), { recursive: true });
    fs.writeFileSync(filename() + '.tmp', contents); fs.renameSync(filename() + '.tmp', filename());
  } catch (error) { console.error('Could not save Afterglow window preferences:', error.message); }
}
function bounds(value, minWidth = 220, minHeight = 220) {
  if (!value || !['x','y','width','height'].every(key => Number.isFinite(value[key])) || value.width < minWidth || value.height < minHeight || value.width > 6000 || value.height > 4000) return undefined;
  const area = screen.getDisplayMatching(value).workArea;
  return { x: Math.round(Math.max(area.x, Math.min(value.x, area.x + area.width - Math.min(value.width, area.width)))), y: Math.round(Math.max(area.y, Math.min(value.y, area.y + area.height - Math.min(value.height, area.height)))), width: Math.round(value.width), height: Math.round(value.height) };
}
module.exports = { read, write, bounds };
