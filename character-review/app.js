const $ = selector => document.querySelector(selector);
const state = { characters: [], deleted: [], selected: new Set(), view: 'all', search: '', csrf: '', detail: null, viewer: null, viewerGeneration: 0, busy: false };
const escape = value => String(value ?? '').replace(/[&<>"']/g, char => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[char]));
const size = bytes => bytes >= 1024 ** 3 ? `${(bytes / 1024 ** 3).toFixed(1)} GB` : `${(bytes / 1024 ** 2).toFixed(1)} MB`;
let toastTimer;
function toast(message) { $('#toast').textContent = message; $('#toast').hidden = false; clearTimeout(toastTimer); toastTimer = setTimeout(() => $('#toast').hidden = true, 3500); }
function error(message) { $('#error').textContent = message; $('#error').hidden = false; }
async function action(endpoint, body) {
  const response = await fetch(`/api/${endpoint}`, { method: 'POST', headers: { 'content-type': 'application/json', 'x-character-review-token': state.csrf }, body: JSON.stringify(body) });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || 'The action could not be completed');
  return result;
}
async function withBusy(work) {
  if (state.busy) return;
  state.busy = true;
  document.querySelectorAll('button').forEach(button => button.disabled = true);
  $('#error').hidden = true;
  try { await work(); } catch (failure) { error(failure.message); }
  finally { state.busy = false; document.querySelectorAll('button').forEach(button => button.disabled = false); }
}
async function refresh() {
  const response = await fetch('/api/library');
  if (!response.ok) throw new Error('The character library could not be loaded');
  const library = await response.json();
  Object.assign(state, library);
  state.selected = new Set([...state.selected].filter(id => state.characters.some(c => c.id === id)));
  $('#workspace-path').textContent = library.workspace;
  render();
}
function visibleCharacters() {
  return state.characters.filter(character => (state.view === 'all' || (state.view === 'kept' ? character.kept : !character.kept)) && `${character.name} ${character.style} ${character.group} ${character.format}`.toLowerCase().includes(state.search));
}
function updateSelection() {
  const count = state.selected.size;
  $('#selection-bar').hidden = count === 0 || state.view === 'deleted';
  $('#selection-count').textContent = count;
  $('#selection-label').textContent = `${count === 1 ? 'character' : 'characters'} selected`;
  document.querySelectorAll('.card').forEach(card => { const selected = state.selected.has(card.dataset.id); card.classList.toggle('selected', selected); card.querySelector('input').checked = selected; });
  const visible = visibleCharacters();
  $('#select-visible').textContent = visible.length && visible.every(c => state.selected.has(c.id)) ? 'Deselect visible' : 'Select visible';
}
function render() {
  const kept = state.characters.filter(c => c.kept).length;
  $('#total-count').textContent = state.characters.length;
  $('#count-all').textContent = state.characters.length;
  $('#count-unreviewed').textContent = state.characters.length - kept;
  $('#count-kept').textContent = kept;
  $('#count-deleted').textContent = state.deleted.reduce((count, batch) => count + batch.characters.length, 0);
  document.querySelectorAll('.tab').forEach(tab => { const active = tab.dataset.view === state.view; tab.classList.toggle('active', active); tab.setAttribute('aria-current', active ? 'page' : 'false'); });
  $('#select-visible').hidden = state.view === 'deleted';
  if (state.view === 'deleted') {
    const batches = state.deleted.filter(batch => batch.characters.some(c => c.name.toLowerCase().includes(state.search)));
    $('#grid').innerHTML = batches.map(batch => `<article class="removed-card"><p class="eyebrow">DELETED ${escape(new Date(batch.created).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' }))}</p><h2>${batch.characters.length} ${batch.characters.length === 1 ? 'character' : 'characters'}</h2><p>${batch.characters.map(c => escape(c.name)).join(' · ')}</p><p>${size(batch.bytes)} cleared${batch.olderBuilds?.length ? ` · ${batch.olderBuilds.length} older builds and packages cleared` : ''}</p><p>Permanently deleted.</p></article>`).join('');
    $('#results-label').textContent = 'Deletion history. These assets are permanently deleted.';
    $('#empty').hidden = batches.length > 0;
    $('#empty-title').textContent = state.search ? 'No matching deletions.' : 'No characters deleted.';
    $('#empty-description').textContent = 'A record of each deletion will appear here.';
  } else {
    const characters = visibleCharacters();
    $('#grid').innerHTML = characters.map(c => `<article class="card ${c.kept ? 'kept' : ''}" data-id="${escape(c.id)}"><label class="select-label"><input type="checkbox" aria-label="Select ${escape(c.name)}"></label><span class="type-badge ${c.format === 'Blender' ? 'new' : ''}">${c.format === 'Blender' ? 'EDITABLE · BLENDER' : c.format.includes('+') ? 'IN PROGRESS' : '3D MODEL'}</span><button class="card-preview" data-details="${escape(c.id)}" aria-label="Inspect ${escape(c.name)}">${c.previews.length ? `<img src="${escape(c.previews[0].url)}" alt="${escape(c.name)}" loading="lazy">` : `<span class="missing-preview" aria-hidden="true">${escape(c.name.split(' ').map(x => x[0]).slice(0, 2).join(''))}</span>`}<span class="preview-hint" aria-hidden="true">↗</span></button><div class="card-copy"><div class="card-title-line"><h2>${escape(c.name)}</h2><span class="card-size">${size(c.bytes)}</span></div><p class="card-style">${escape(c.style)}</p><div class="card-bottom"><span class="group">${escape(c.group)}</span><button class="keep-button" data-keep="${escape(c.id)}" aria-pressed="${c.kept}" aria-label="${c.kept ? 'Unmark' : 'Keep'} ${escape(c.name)}"><span class="keep-icon" aria-hidden="true">${c.kept ? '✓' : '+'}</span>${c.kept ? 'Keeping' : 'Keep'}</button></div></div></article>`).join('');
    $('#results-label').textContent = `${characters.length} ${characters.length === 1 ? 'character' : 'characters'}${state.view === 'unreviewed' ? ' left to review' : state.view === 'kept' ? ' marked to keep' : ' in your collection'}`;
    $('#empty').hidden = characters.length > 0;
    $('#empty-title').textContent = state.search ? 'No matching characters.' : state.view === 'kept' ? 'Your keepers will appear here.' : 'All checked off.';
    $('#empty-description').textContent = state.search ? 'Try another name, format, or collection.' : state.view === 'kept' ? 'Press Keep on a character you want to work with.' : 'Every character in the collection has a keep decision.';
  }
  updateSelection();
}
function closeDetails() { $('#details').close(); state.viewerGeneration++; state.viewer?.dispose(); state.viewer = null; state.detail = null; }
async function openDetails(id) {
  const character = state.characters.find(c => c.id === id);
  if (!character) return;
  state.viewer?.dispose(); state.viewer = null; state.detail = id;
  $('#detail-name').textContent = character.name;
  $('#detail-group').textContent = character.group.toUpperCase();
  $('#detail-style').textContent = character.style;
  $('#detail-format').textContent = character.format;
  $('#detail-size').textContent = size(character.bytes);
  $('#detail-path').textContent = character.file;
  $('#detail-source').textContent = character.format === 'Blender' ? 'Editable model with the original rig and muscle controls. Open it in Blender to work on it.' : 'Drag to rotate in 3D. Scroll or pinch to zoom.';
  $('#detail-open').textContent = character.format === 'Blender' ? 'Open in Blender' : 'Open folder';
  $('#detail-keep').textContent = character.kept ? 'Unmark as keeper' : 'Keep this character';
  $('#detail-views').innerHTML = [...character.previews.map((preview, index) => `<button class="view-button ${index === 0 ? 'active' : ''}" data-preview="${index}">${escape(preview.label)}</button>`), ...(character.modelUrl ? ['<button class="view-button" id="view-3d">Explore in 3D</button>'] : [])].join('');
  $('#detail-image').hidden = !character.previews.length;
  $('#detail-image').src = character.previews[0]?.url ?? '';
  $('#detail-image').alt = character.name;
  $('#model-viewer').hidden = true;
  $('#viewer-status').hidden = true;
  $('#details').showModal();
  if (!character.previews.length && character.modelUrl) await show3D(character);
}
async function show3D(character) {
  const generation = ++state.viewerGeneration;
  $('#detail-image').hidden = true; $('#model-viewer').hidden = false;
  $('#viewer-status').textContent = 'Loading the character…'; $('#viewer-status').hidden = false;
  document.querySelectorAll('.view-button').forEach(button => button.classList.toggle('active', button.id === 'view-3d'));
  try {
    state.viewer?.dispose();
    const { createViewer } = await import('/viewer.js');
    const viewer = await createViewer($('#model-viewer'), character.modelUrl);
    if (state.detail !== character.id || !$('#details').open || generation !== state.viewerGeneration) { viewer.dispose(); return; }
    state.viewer = viewer;
    $('#viewer-status').hidden = true;
  } catch (failure) { if (state.detail === character.id && generation === state.viewerGeneration) $('#viewer-status').textContent = `3D preview could not load: ${failure.message}`; }
}
function confirmRemoval() {
  const characters = state.characters.filter(c => state.selected.has(c.id));
  if (!characters.length) return;
  $('#confirmation-list').innerHTML = characters.map(c => `<li><span>${escape(c.name)}</span><span>${size(c.bytes)}</span></li>`).join('');
  $('#confirm-removal').textContent = `Delete ${characters.length} ${characters.length === 1 ? 'character' : 'characters'} permanently`;
  $('#confirmation').showModal();
}

$('#grid').addEventListener('change', event => { const card = event.target.closest('.card'); if (!card) return; event.target.checked ? state.selected.add(card.dataset.id) : state.selected.delete(card.dataset.id); updateSelection(); });
$('#grid').addEventListener('click', event => {
  const details = event.target.closest('[data-details]'); if (details) { openDetails(details.dataset.details).catch(failure => error(failure.message)); return; }
  const keeper = event.target.closest('[data-keep]'); if (keeper) { const c = state.characters.find(c => c.id === keeper.dataset.keep); withBusy(async () => { await action('keep', { ids: [c.id], kept: !c.kept }); await refresh(); }); }
});
$('.tabs').addEventListener('click', event => { const tab = event.target.closest('[data-view]'); if (!tab) return; state.view = tab.dataset.view; render(); });
$('#search').addEventListener('input', event => { state.search = event.target.value.trim().toLowerCase(); render(); });
$('#select-visible').addEventListener('click', () => { const characters = visibleCharacters(); const deselect = characters.every(c => state.selected.has(c.id)); for (const c of characters) deselect ? state.selected.delete(c.id) : state.selected.add(c.id); updateSelection(); });
$('#clear-selection').addEventListener('click', () => { state.selected.clear(); updateSelection(); });
$('#keep-selected').addEventListener('click', () => withBusy(async () => { const count = state.selected.size; await action('keep', { ids: [...state.selected], kept: true }); state.selected.clear(); await refresh(); toast(`${count} ${count === 1 ? 'character' : 'characters'} marked to keep.`); }));
$('#remove-selected').addEventListener('click', confirmRemoval);
$('#cancel-removal').addEventListener('click', () => $('#confirmation').close());
$('#confirm-removal').addEventListener('click', () => withBusy(async () => { const count = state.selected.size; await action('remove', { ids: [...state.selected], permanent: true }); $('#confirmation').close(); state.selected.clear(); await refresh(); toast(`${count} ${count === 1 ? 'character' : 'characters'} permanently deleted.`); }));
$('#refresh').addEventListener('click', () => withBusy(refresh));
$('#close-details').addEventListener('click', closeDetails);
$('#details').addEventListener('cancel', event => { event.preventDefault(); closeDetails(); });
$('#details').addEventListener('click', event => { if (event.target === $('#details')) { const rect = event.target.getBoundingClientRect(); if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) closeDetails(); } });
$('#detail-views').addEventListener('click', event => { const c = state.characters.find(c => c.id === state.detail); const button = event.target.closest('button'); if (!button || !c) return; if (button.id === 'view-3d') { show3D(c); return; } state.viewerGeneration++; state.viewer?.dispose(); state.viewer = null; $('#model-viewer').hidden = true; $('#viewer-status').hidden = true; $('#detail-image').hidden = false; $('#detail-image').src = c.previews[Number(button.dataset.preview)].url; document.querySelectorAll('.view-button').forEach(b => b.classList.toggle('active', b === button)); });
$('#detail-keep').addEventListener('click', () => withBusy(async () => { const c = state.characters.find(c => c.id === state.detail); await action('keep', { ids: [c.id], kept: !c.kept }); closeDetails(); await refresh(); }));
$('#detail-open').addEventListener('click', () => withBusy(async () => { const c = state.characters.find(c => c.id === state.detail); await action('open', { id: c.id, target: c.format === 'Blender' ? 'blender' : 'folder' }); }));
$('#detail-remove').addEventListener('click', () => { state.selected.add(state.detail); closeDetails(); updateSelection(); confirmRemoval(); });
window.addEventListener('pageshow', event => { if (event.persisted) refresh().catch(failure => error(failure.message)); });
refresh().catch(failure => { error(failure.message); $('#results-label').textContent = 'Library unavailable. Press Refresh to try again.'; });
