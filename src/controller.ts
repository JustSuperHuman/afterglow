import { mountControls } from './controls';

// The desktop app gives the floating controls a window of their own: clear glass over the whole
// screen that only takes clicks where the card is.
const bridge = window.desktop!;
document.title = 'Afterglow controls';
document.documentElement.classList.add('controls-window');
const controls = mountControls(document.querySelector<HTMLElement>('#app')!, {
  command: (action, value) => { void bridge.controllerCommand({ action, value }).catch(() => {}); },
  hit: (rect, dragging) => bridge.controlsHit(rect, dragging),
  menu: dock => bridge.controlsMenu(dock),
  drop: async file => { if (file.size <= 250 * 1024 * 1024) bridge.importFile({ name: file.name, bytes: new Uint8Array(await file.arrayBuffer()) }); },
});
bridge.onControllerState(controls.receive); void bridge.controllerSnapshot().then(state => { if (state) controls.receive(state); });
bridge.onControlsDock(controls.dockTo); bridge.onControlsPointer(controls.hover);
Object.assign(window, { __controls: controls });
