import installedAssets from 'virtual:installed-assets';
export const demoTracks = [
  { id: '0ociyIXY5cA', name: 'TVBOO — Something 4 Ur Mind', label: 'Something 4 Ur Mind · TVBOO' },
  { id: 'FNbh2mRdyUs', name: 'Daddy Yankee — Gasolina (DJ XAN Remix)', label: 'Gasolina · DJ XAN Remix' },
  { id: 'tNHXDNaNqsU', name: 'Ian Asher — Take Me (To The Moon)', label: 'Take Me (To The Moon) · Ian Asher' },
].filter(track => installedAssets.audio.includes(`${track.id}.m4a`));
