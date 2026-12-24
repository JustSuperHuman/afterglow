import { readPreference, savePreference } from './preferences';
/** Keep the preview in view while exposing one set of creative controls at a time. */
export function setupDirectorTabs() {
  const container = document.querySelector<HTMLElement>('.director-content')!;
  const panels = Array.from(container.querySelectorAll<HTMLElement>(':scope > .control-section'));
  const labels = ['Look', 'Motion', 'Layers', 'Effects', 'Output'];
  const nav = document.createElement('div');
  nav.className = 'director-tabs'; nav.setAttribute('role', 'tablist'); nav.setAttribute('aria-label', 'Creative controls');
  nav.innerHTML = labels.map((label, index) => `<button id="director-tab-${index}" role="tab" aria-controls="director-panel-${index}" data-panel="${index}">${label}</button>`).join('');
  container.before(nav);
  function activate(index: number) {
    panels.forEach((panel, i) => { panel.id = `director-panel-${i}`; panel.setAttribute('role', 'tabpanel'); panel.setAttribute('aria-labelledby', `director-tab-${i}`); panel.hidden = i !== index; });
    nav.querySelectorAll<HTMLButtonElement>('button').forEach((button, i) => { button.setAttribute('aria-selected', String(i === index)); button.tabIndex = i === index ? 0 : -1; });
    container.scrollTop = 0; savePreference('directorTab', index);
  }
  nav.onclick = event => { const button = (event.target as HTMLElement).closest<HTMLButtonElement>('[data-panel]'); if (button) activate(Number(button.dataset.panel)); };
  nav.onkeydown = event => {
    const index = Number((event.target as HTMLElement).dataset.panel);
    if (!Number.isFinite(index) || !['ArrowRight', 'ArrowLeft', 'Home', 'End'].includes(event.key)) return;
    event.preventDefault(); const next = event.key === 'Home' ? 0 : event.key === 'End' ? labels.length - 1 : (index + (event.key === 'ArrowRight' ? 1 : labels.length - 1)) % labels.length;
    activate(next); nav.querySelector<HTMLButtonElement>(`[data-panel="${next}"]`)!.focus();
  };
  const saved = readPreference('directorTab');
  activate(typeof saved === 'number' && Number.isInteger(saved) && saved >= 0 && saved < labels.length ? saved : 0);
}
