import { readPreference, savePreference } from './preferences';
import { characters, discoveredCharacters, requestedCharacters, thumbnailUrl, type Character } from './characters';
import './library.css';

type Shelf = 'installed' | 'discover' | 'pending';
type Options = {
  host: HTMLElement;
  current: () => string;
  select: (character: Character) => Promise<boolean>;
  import: () => void;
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
  let query = '', onlyFavorites = readPreference('library.favoritesOnly') === true, sort = readPreference('library.sort') === 'name' ? 'name' : 'curated', busy = false;
  let focused = shelf === 'installed' ? options.current() || characters[0].id : shelf === 'discover' ? discoveredCharacters[0].id : requestedCharacters[0].id;
  host.innerHTML = `<div class="cast-header"><div><h2>Your next headliner<span>.</span></h2><p>A familiar face. A whole new performance.</p></div><button class="button subtle" id="gallery-import">↑ Import character</button></div>
    <div class="cast-shelves" role="tablist" aria-label="Character collections">${[['installed', 'Ready to dance', characters.length], ['discover', 'Franchise finds', discoveredCharacters.length], ['pending', 'Needs preparation', requestedCharacters.length]].map(([id, label, count]) => `<button role="tab" id="shelf-${id}" data-shelf="${id}" aria-controls="cast-results">${label}<span>${count}</span></button>`).join('')}</div>
    <div class="cast-tools"><label class="cast-search"><svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 5 5"/></svg><input id="cast-search" type="search" placeholder="Search characters, franchises, styles…" aria-label="Search character library" autocomplete="off"/></label><button id="cast-favorites" class="cast-filter" aria-pressed="false">${star}<span>Favorites</span></button><select id="cast-sort" aria-label="Sort characters"><option value="curated">Curated order</option><option value="name">Name A–Z</option></select></div>
    <div class="cast-layout"><section class="cast-collection"><p class="cast-context" id="cast-context"></p><div id="cast-results" role="tabpanel" tabindex="0"><div id="cast-grid" class="cast-grid"></div></div><p id="cast-count" class="cast-count" role="status" aria-live="polite"></p></section><aside id="cast-detail" class="cast-detail" aria-label="Character details"></aside></div>
    <div class="cast-footer"><span id="character-feedback" role="status" aria-live="polite">Choose a performer. Your track and playback position stay in place.</span><span class="cast-local">● Local library</span></div>`;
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
    .filter(c => c.search.toLocaleLowerCase().includes(query.toLocaleLowerCase().trim()) && (!onlyFavorites || favorites.has(c.id)))
    .sort((a, b) => sort === 'name' ? a.name.localeCompare(b.name) : 0);

  function detail() {
    const target = get('#cast-detail');
    const installed = characters.find(c => c.id === focused);
    const discover = discoveredCharacters.find(c => c.id === focused);
    const pending = requestedCharacters.find(c => c.id === focused);
    const entry = installed || discover || pending;
    if (!entry) { target.innerHTML = '<div class="cast-detail-empty">Find your next performer.<small>Select a card to see its details.</small></div>'; return; }
    const title = installed ? franchise(installed.id) : discover ? discover.franchise : 'Awaiting preparation';
    const status = installed ? options.current() === entry.id ? 'On stage now' : 'Installed · dance-ready' : discover ? 'Creator rig · not installed' : 'Not dance-ready';
    target.innerHTML = `<button id="cast-back" class="cast-back">← Back to characters</button><div class="cast-detail-image ${installed ? '' : 'source-image'}"><img src="${thumb(entry.id)}" alt="${escape(entry.name)} preview"/></div><div class="cast-detail-copy"><span class="cast-kicker">${escape(title)}</span><h3>${escape(entry.name)}</h3><span class="cast-status ${installed ? 'ready' : ''}">${status}</span>
      ${installed ? `<p>${escape(installed.style)}. Uses the studio’s shared dance library and follows your music.</p><dl><div><dt>Collection</dt><dd>${escape(installed.source ?? 'Adobe Mixamo · shared mocap')}</dd></div><div><dt>Playback</dt><dd>Track position stays in place</dd></div></dl>${installed.rights ? `<details class="cast-rights"><summary>Source & usage notes</summary><p>${escape(installed.rights)}</p>${installed.url ? `<button class="button subtle" data-source="${installed.url}">View creator ↗</button>` : ''}</details>` : ''}<button class="button primary cast-action" data-use="${entry.id}" ${busy || options.current() === entry.id ? 'disabled' : ''}>${busy ? 'Loading performer…' : options.current() === entry.id ? 'On stage' : 'Use on stage'}</button>` : discover ? `<p>${escape(discover.detail)}</p><div class="cast-tags">${discover.features.map(feature => `<span>${escape(feature)}</span>`).join('')}</div><dl><div><dt>Creator</dt><dd>${escape(discover.author)}</dd></div><div><dt>Format</dt><dd>${escape(discover.format)}</dd></div><div><dt>Rig</dt><dd>${escape(discover.rig)}</dd></div></dl><button class="button primary cast-action" data-source="${discover.url}">View creator & download ↗</button><p class="cast-next"><strong>Before it can dance</strong>${escape(discover.preparation)}</p><details class="cast-rights"><summary>Source & usage notes</summary><p>${escape(discover.rights)}</p><p>Listing checked ${discover.checked}. Rig features are creator-described; the local file and dance compatibility have not been verified. Download may require creator checkout.</p></details>` : `<p>${escape(pending!.status)}</p><p>Prepare a compatible skinned GLB or FBX before importing this selection.</p><button class="button subtle cast-action" data-source="https://sketchfab.com/3d-models/${pending!.slug}-${pending!.uid}">View creator & download ↗</button><p class="cast-next">By ${escape(pending!.author)} · CC BY 4.0. Credit the creator when sharing.</p>`}</div>`;
  }
  function render() {
    rememberedShelf = shelf;
    savePreference('library.shelf', shelf); savePreference('library.favoritesOnly', onlyFavorites); savePreference('library.sort', sort);
    get('#cast-favorites').setAttribute('aria-pressed', String(onlyFavorites)); get<HTMLSelectElement>('#cast-sort').value = sort;
    host.querySelectorAll<HTMLButtonElement>('[data-shelf]').forEach(button => { const active = button.dataset.shelf === shelf; button.setAttribute('aria-selected', String(active)); button.tabIndex = active ? 0 : -1; });
    get('#cast-results').setAttribute('aria-labelledby', `shelf-${shelf}`);
    get('#cast-context').textContent = shelf === 'installed' ? 'Click a performer to put them on stage. Music timing stays in place.' : shelf === 'discover' ? 'Creator-published fan rigs from familiar worlds. Download and prepare them before importing.' : 'Saved selections that still need rig verification or mesh repair.';
    const list = entries();
    get('#cast-grid').dataset.shelf = shelf;
    if (!list.some(c => c.id === focused)) focused = list[0]?.id ?? '';
    get('#cast-grid').innerHTML = list.length ? list.map(c => `<article class="cast-card ${focused === c.id ? 'is-focused' : ''}"><button class="cast-card-main" ${shelf === 'installed' ? `data-character="${c.id}"` : `data-inspect="${c.id}"`} aria-pressed="${shelf === 'installed' ? options.current() === c.id : focused === c.id}" ${busy && shelf === 'installed' ? 'disabled' : ''}><span class="cast-card-image ${shelf === 'installed' ? '' : 'source-image'}"><img src="${thumb(c.id)}" alt="" loading="lazy"/><span class="cast-card-badge ${shelf === 'installed' ? 'ready' : ''}">${shelf === 'installed' ? options.current() === c.id ? '● ON STAGE' : 'READY TO DANCE' : shelf === 'discover' ? 'BLENDER RIG' : 'NEEDS PREPARATION'}</span></span><span class="cast-card-copy"><strong>${escape(c.name)}</strong><small>${escape(c.sub)}</small></span></button><button class="cast-star ${favorites.has(c.id) ? 'is-favorite' : ''}" data-favorite="${c.id}" aria-label="Favorite ${escape(c.name)}" aria-pressed="${favorites.has(c.id)}">${star}</button></article>`).join('') : '<div class="cast-empty"><strong>No characters found</strong><p>Try another name, franchise, or style.</p><button class="button subtle" id="cast-reset">Clear filters</button></div>';
    get('#cast-count').textContent = `${list.length} ${list.length === 1 ? 'character' : 'characters'}${onlyFavorites ? ' in favorites' : ''}`;
    detail();
  }
  async function select(id: string) {
    const character = characters.find(c => c.id === id);
    if (!character || busy) return;
    focused = id;
    if (options.current() === id) { render(); return; }
    busy = true; render(); feedback(`Loading ${character.name}…`);
    try {
      const loaded = await options.select(character);
      feedback(loaded ? `${character.name} is on stage. Music timing preserved.` : 'Character change canceled. Your current performer is unchanged.');
    } catch (error) { feedback(error instanceof Error ? error.message : 'Character could not load. Please try again.'); }
    finally { busy = false; if (mounted()) { render(); host.querySelector<HTMLButtonElement>(`[data-character="${id}"]`)?.focus({ preventScroll: true }); } }
  }
  host.onclick = event => {
    const button = (event.target as HTMLElement).closest<HTMLButtonElement>('button'); if (!button) return;
    if (button.dataset.shelf) { shelf = button.dataset.shelf as Shelf; render(); }
    else if (button.dataset.favorite) { const id = button.dataset.favorite; favorites.has(id) ? favorites.delete(id) : favorites.add(id); try { localStorage.setItem('afterglow.cast.favorites', JSON.stringify([...favorites])); } catch { feedback('Favorites are available for this session; storage is unavailable.'); } render(); host.querySelector<HTMLButtonElement>(`[data-favorite="${id}"]`)?.focus({ preventScroll: true }); }
    else if (button.dataset.character || button.dataset.use) void select(button.dataset.character ?? button.dataset.use!);
    else if (button.dataset.inspect) { focused = button.dataset.inspect; render(); if (matchMedia('(max-width:680px)').matches) { get('#cast-back').focus({ preventScroll: true }); get('#cast-detail').scrollIntoView({ block: 'start' }); } else host.querySelector<HTMLButtonElement>(`[data-inspect="${focused}"]`)?.focus({ preventScroll: true }); }
    else if (button.id === 'cast-back') { host.querySelector<HTMLButtonElement>(`[data-inspect="${focused}"], [data-character="${focused}"]`)?.focus(); }
    else if (button.dataset.source) void options.source(button.dataset.source).catch(() => feedback('Could not open the creator page. Please try again.'));
    else if (button.id === 'gallery-import') options.import();
    else if (button.id === 'cast-favorites') { onlyFavorites = !onlyFavorites; button.setAttribute('aria-pressed', String(onlyFavorites)); render(); }
    else if (button.id === 'cast-reset') { query = ''; onlyFavorites = false; get<HTMLInputElement>('#cast-search').value = ''; get('#cast-favorites').setAttribute('aria-pressed', 'false'); render(); get('#cast-search').focus(); }
  };
  host.querySelector('.cast-shelves')!.addEventListener('keydown', event => {
    const key = (event as KeyboardEvent).key, shelves: Shelf[] = ['installed', 'discover', 'pending'];
    if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(key)) return;
    event.preventDefault(); shelf = shelves[key === 'Home' ? 0 : key === 'End' ? 2 : (shelves.indexOf(shelf) + (key === 'ArrowRight' ? 1 : 2)) % 3]; render(); get(`#shelf-${shelf}`).focus();
  });
  get<HTMLInputElement>('#cast-search').oninput = event => { query = (event.target as HTMLInputElement).value; render(); };
  get<HTMLSelectElement>('#cast-sort').onchange = event => { sort = (event.target as HTMLSelectElement).value; render(); };
  render();
}
