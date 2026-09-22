import { existsSync, readdirSync } from 'node:fs';
import path from 'node:path';

export function assetManifest(root) {
  const files = folder => existsSync(path.join(root, folder)) ? readdirSync(path.join(root, folder)).sort() : [];
  return { models: files('models').filter(file => file.endsWith('.glb')), audio: files('audio').filter(file => file.endsWith('.m4a')), images: [...files('models/thumbs').map(file => `thumbs/${file}`), ...files('models/discover').map(file => `discover/${file}`)] };
}

export function installedAssets(root) {
  const id = 'virtual:installed-assets', resolved = '\0' + id;
  return {
    name: 'afterglow-installed-assets',
    resolveId(source) { if (source === id) return resolved; },
    load(source) { if (source === resolved) return `export default ${JSON.stringify(assetManifest(root))};`; },
    configureServer(server) {
      server.watcher.add(root);
      const changed = file => {
        if (!file.startsWith(root + path.sep)) return;
        const module = server.moduleGraph.getModuleById(resolved);
        if (module) server.moduleGraph.invalidateModule(module);
        server.ws.send({ type: 'full-reload' });
      };
      server.watcher.on('add', changed).on('unlink', changed);
    },
  };
}
