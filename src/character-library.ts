import { readPreference, savePreference } from './preferences';
import { characters, discoveredCharacters, requestedCharacters, thumbnailUrl, type Character } from './characters';
import { framing } from './portrait';
import { icon } from './icons';

type Shelf = 'installed' | 'discover' | 'pending';
type Options = {
  host: HTMLElement;
  current: () => string;
  select: (character: Character) => Promise<boolean>;
  source: (url: string) => Promise<void>;
  shelf?: Shelf;
};
const escape = (text: string) => text.replace(/[&<>"']/g, value => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[value]!);
const star = '<svg viewBox="0 0 24 24" width="17" height="17" aria-hidden="true"><path d="m12 3 2.8 5.7 6.2.9-4.5 4.4 1.1 6.2-5.6-3-5.6 3 1.1-6.2L3 9.6l6.2-.9Z" fill="none" stroke="currentColor" stroke-width="1.5"/></svg>';
const franchise = (id: string) => characters.find(c => c.id === id)?.franchise ?? (['grace', 'leon'].includes(id) ? 'Resident Evil · supplied model' : id === 'chibi-idle' ? 'Original · anime' : ['debbie'].includes(id) ? 'Original · supplied model' : 'Mixamo collection');
const savedShelf = readPreference('library.shelf');
let rememberedShelf: Shelf = savedShelf === 'discover' || savedShelf === 'pending' ? savedShelf : 'installed';
let favorites = new Set<string>();
try { const saved: unknown = JSON.parse(localStorage.getItem('afterglow.cast.favorites') ?? '[]'); if (Array.isArray(saved)) favorites = new Set(saved.filter((id): id is string => typeof id === 'string')); } catch { /* Storage is optional. */ }

export function mountCharacterLibrary(options: Options) {
  const { host } = options;
  let shelf: Shelf = options.shelf ?? rememberedShelf;
  let query = '', onlyFavorites = readPreference('library.favoritesOnly') === true, busy = false;
  let focused = shelf === 'installed' ? options.current() || characters[0].id : shelf === 'discover' ? discoveredCharacters[0].id : requestedCharacters[0].id;
  host.innerHTML = `<div class="cast-tools"><div class="segments cast-shelves" role="tablist" aria-label="Dancers">${[['installed', 'Ready', characters.length], ['discover', 'Find more', discoveredCharacters.length], ['pending', 'In preparation', requestedCharacters.length]].map(([id, label, count]) => `<button role="tab" id="shelf-${id}" data-shelf="${id}" aria-controls="cast-results">${label} <span>${count}</span></button>`).join('')}</div>
    <label class="search">${icon('search', 15)}<input id="cast-search" type="search" placeholder="Search" aria-label="Search dancers" autocomplete="off"/></label><button id="cast-favorites" class="cast-filter" aria-pressed="false" aria-label="Favorites only" title="Favorites only">${star}</button></div>
    <p class="cast-context" id="cast-context"></p>
    <div class="cast-layout"><div id="cast-results" role="tabpanel" tabindex="-1"><div id="cast-grid" class="cast-grid"></div></div><aside id="cast-detail" class="cast-detail" aria-label="Dancer details"></aside></div>
    <p id="cast-count" class="sr-only" role="status" aria-live="polite"></p><p id="character-feedback" class="footnote" role="status" aria-live="polite"></p>`;
  const get = <T extends HTMLElement = HTMLElement>(selector: string) => host.querySelector<T>(selector)!;
  const originalGrid = get('#cast-grid');
  const mounted = () => host.isConnected && host.querySelector('#cast-grid') === originalGrid;
  const feedback = (message: string) => { if (mounted()) get('#character-feedback').textContent = message; };
  const thumb = (id: string) => {
    const installed = characters.find(c => c.id === id);
    if (installed) return thumbnailUrl(`thumbs/${installed.thumbnail ?? `${id}.png`}`);
    const discover = discoveredCharacters.find(c => c.id === id);
    return thumbnailUrl(discover ? `discover/${discover.thumbnail}` : `thumbs/${id}.jpg`);
  };
  const entries = () => (shelf === 'installed' ? characters.map(c => ({ id: c.id, name: c.name, sub: franchise(c.id), search: `${c.name} ${c.style} ${franchise(c.id)} ${c.source ?? ''}` })) : shelf === 'discover' ? discoveredCharacters.map(c => ({ id: c.id, name: c.name, sub: c.franchise, search: `${c.name} ${c.franchise} ${c.author} ${c.rig} ${c.features.join(' ')}` })) : requestedCharacters.map(c => ({ id: c.id, name: c.name, sub: c.author, search: `${c.name} ${c.author} ${c.status}` })))
    .filter(c => c.search.toLocaleLowerCase().includes(query.toLocaleLowerCase().trim()) && (!onlyFavorites || favorites.has(c.id)));

  function detail() {
    const target = get('#cast-detail');
    const installed = characters.find(c => c.id === focused);
    const discover = discoveredCharacters.find(c => c.id === focused);
    const pending = requestedCharacters.find(c => c.id === focused);
    const entry = installed || discover || pending;
    target.dataset.shelf = shelf;
    if (!entry) { target.innerHTML = ''; return; }
    const known = installed ?? discover, rights = known?.rights ? `<p>${escape(known.rights)}</p>` : '';
    if (installed) { target.innerHTML = `<details class="cast-rights"><summary>About ${escape(installed.name)}</summary><p>${escape(installed.style)}. ${escape(installed.source ?? 'From the Adobe Mixamo collection')}.</p>${rights}${installed.url ? `<button class="button" data-source="${installed.url}">See the creator’s page</button>` : ''}</details>`; return; }
    target.innerHTML = `<button id="cast-back" class="cast-back">Back to the list</button><div class="cast-detail-image"><img src="${thumb(entry.id)}" alt="${escape(entry.name)}"/></div><h3>${escape(entry.name)}</h3><span class="cast-kicker">${escape(discover ? `${discover.franchise} · by ${discover.author}` : `By ${pending!.author}`)}</span>
      ${discover ? `<p>${escape(discover.detail)}</p><p><strong>Before it can dance.</strong> ${escape(discover.preparation)}</p>` : `<p>${escape(pending!.status)}</p>`}${rights ? `<details class="cast-rights"><summary>Usage notes</summary>${rights}</details>` : ''}<button class="button primary" data-source="${discover?.url ?? `https://sketchfab.com/3d-models/${pending!.slug}-${pending!.uid}`}">${discover ? 'Get it from the creator' : 'See the creator’s page'}</button>`;
  }
  function render() {
    rememberedShelf = shelf;
    savePreference('library.shelf', shelf); savePreference('library.favoritesOnly', onlyFavorites);
    get('#cast-favorites').setAttribute('aria-pressed', String(onlyFavorites));
    host.querySelectorAll<HTMLButtonElement>('[data-shelf]').forEach(button => { const active = button.dataset.shelf === shelf; button.setAttribute('aria-selected', String(active)); button.tabIndex = active ? 0 : -1; });
    get('#cast-results').setAttribute('aria-labelledby', `shelf-${shelf}`);
    get('#cast-context').textContent = shelf === 'installed' ? '' : shelf === 'discover' ? 'Fan-made dancers from familiar worlds. Download one, prepare it, then bring it in.' : 'Saved for later. These still need work before they can dance.';
    const list = entries();
    get('#cast-grid').dataset.shelf = shelf;
    if (!list.some(c => c.id === focused)) focused = list[0]?.id ?? '';
    get('#cast-grid').innerHTML = list.length ? list.map(c => { const on = shelf === 'installed' && options.current() === c.id; return `<article class="cast-card"${on ? ' data-on' : ''}${focused === c.id ? ' data-focused' : ''}><button class="cast-card-main" ${shelf === 'installed' ? `data-character="${c.id}"` : `data-inspect="${c.id}"`} aria-pressed="${shelf === 'installed' ? on : focused === c.id}" ${busy && shelf === 'installed' ? 'disabled' : ''}><span class="cast-card-image"><img src="${thumb(c.id)}" alt="" loading="lazy"/></span><strong>${escape(c.name)}</strong><small title="${escape(c.sub)}">${escape(c.sub.split(' · ')[0])}</small></button><button class="cast-star" data-favorite="${c.id}" aria-label="Favorite ${escape(c.name)}" aria-pressed="${favorites.has(c.id)}">${star}</button></article>`; }).join('') : '<div class="cast-empty"><strong>Nobody by that name</strong><button class="button" id="cast-reset">Show everyone</button></div>';
    get('#cast-grid').querySelectorAll<HTMLImageElement>('.cast-card-image img').forEach(image => { void framing(image.src).then(({ whole }) => { if (whole) image.style.setProperty('object-view-box', whole); }); });
    get('#cast-count').textContent = `${list.length} ${list.length === 1 ? 'dancer' : 'dancers'}${onlyFavorites ? ' in favorites' : ''}`;
    detail();
  }
  async function select(id: string) {
    const character = characters.find(c => c.id === id);
    if (!character || busy) return;
    focused = id;
    if (options.current() === id) { render(); return; }
    busy = true; render(); feedback(`${character.name} is getting ready…`);
    try {
      const loaded = await options.select(character);
      feedback(loaded ? '' : 'Your current dancer stays on.');
    } catch (error) { feedback(error instanceof Error ? error.message : 'That dancer could not load. Try again.'); }
    finally { busy = false; if (mounted()) { render(); host.querySelector<HTMLButtonElement>(`[data-character="${id}"]`)?.focus({ preventScroll: true }); } }
  }
  host.onclick = event => {
    const button = (event.target as HTMLElement).closest<HTMLButtonElement>('button'); if (!button) return;
    if (button.dataset.shelf) { shelf = button.dataset.shelf as Shelf; render(); }
    else if (button.dataset.favorite) { const id = button.dataset.favorite; favorites.has(id) ? favorites.delete(id) : favorites.add(id); try { localStorage.setItem('afterglow.cast.favorites', JSON.stringify([...favorites])); } catch { feedback('Favorites are available for this session; storage is unavailable.'); } render(); host.querySelector<HTMLButtonElement>(`[data-favorite="${id}"]`)?.focus({ preventScroll: true }); }
    else if (button.dataset.character || button.dataset.use) void select(button.dataset.character ?? button.dataset.use!);
    else if (button.dataset.inspect) { focused = button.dataset.inspect; render(); if (host.clientWidth < 560) { get('#cast-back').focus({ preventScroll: true }); get('#cast-detail').scrollIntoView({ block: 'start' }); } else host.querySelector<HTMLButtonElement>(`[data-inspect="${focused}"]`)?.focus({ preventScroll: true }); }
    else if (button.id === 'cast-back') { host.querySelector<HTMLButtonElement>(`[data-inspect="${focused}"], [data-character="${focused}"]`)?.focus(); }
    else if (button.dataset.source) void options.source(button.dataset.source).catch(() => feedback('The page could not open. Try again.'));
    else if (button.id === 'cast-favorites') { onlyFavorites = !onlyFavorites; button.setAttribute('aria-pressed', String(onlyFavorites)); render(); }
    else if (button.id === 'cast-reset') { query = ''; onlyFavorites = false; get<HTMLInputElement>('#cast-search').value = ''; get('#cast-favorites').setAttribute('aria-pressed', 'false'); render(); get('#cast-search').focus(); }
  };
  host.querySelector('.cast-shelves')!.addEventListener('keydown', event => {
    const key = (event as KeyboardEvent).key, shelves: Shelf[] = ['installed', 'discover', 'pending'];
    if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(key)) return;
    event.preventDefault(); shelf = shelves[key === 'Home' ? 0 : key === 'End' ? 2 : (shelves.indexOf(shelf) + (key === 'ArrowRight' ? 1 : 2)) % 3]; render(); get(`#shelf-${shelf}`).focus();
  });
  get<HTMLInputElement>('#cast-search').oninput = event => { query = (event.target as HTMLInputElement).value; render(); };
  render();
  return { refresh: render };
}
