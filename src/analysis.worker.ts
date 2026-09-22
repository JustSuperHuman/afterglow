import { analyze } from './analysis.mjs';
self.onmessage = (event: MessageEvent<{ samples: Float32Array; sampleRate: number }>) => {
  try { const result = analyze(event.data.samples, event.data.sampleRate, (progress: number) => self.postMessage({ progress })); self.postMessage({ result }); }
  catch (error) { self.postMessage({ error: error instanceof Error ? error.message : String(error) }); }
};
