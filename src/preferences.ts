/** Small, versioned preferences. Invalid or unavailable storage never blocks startup. */
const prefix = 'afterglow.preferences.v1.';
export function readPreference(key: string): unknown {
  try { return JSON.parse(localStorage.getItem(prefix + key) ?? 'null'); } catch { return null; }
}
export function savePreference(key: string, value: unknown) {
  try { localStorage.setItem(prefix + key, JSON.stringify(value)); }
  catch { queueMicrotask(() => document.dispatchEvent(new CustomEvent('preference-save-error'))); }
}
export function savedCharacter(ids: string[], fallback: string, companion = false): string {
  const saved = readPreference(companion ? 'secondCharacter' : 'character');
  return typeof saved === 'string' && ids.includes(saved) ? saved : fallback;
}
/** Restore through the real handlers, so controls and renderer always agree. */
export function persistControls(selectors: string[], namespace = 'studio', root: ParentNode = document) {
  const elements = selectors.flatMap(selector => Array.from(root.querySelectorAll<HTMLInputElement | HTMLSelectElement>(selector)));
  for (const element of elements) {
    const key = `${namespace}.${element.id || element.dataset.layer}`;
    const saved = readPreference(key);
    if (element instanceof HTMLInputElement && element.type === 'checkbox') {
      if (typeof saved === 'boolean') { element.checked = saved; element.dispatchEvent(new Event('change', { bubbles: true })); }
    } else if (typeof saved === 'string') {
      const valid = element instanceof HTMLSelectElement ? Array.from(element.options).some(option => option.value === saved) : Number.isFinite(Number(saved)) && Number(saved) >= Number(element.min) && Number(saved) <= Number(element.max);
      if (valid) { element.value = saved; element.dispatchEvent(new Event('input', { bubbles: true })); element.dispatchEvent(new Event('change', { bubbles: true })); }
    }
    const save = () => savePreference(key, element instanceof HTMLInputElement && element.type === 'checkbox' ? element.checked : element.value);
    element.addEventListener('input', save); element.addEventListener('change', save);
  }
}
