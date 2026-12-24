import { promises as fs } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { planDeletion, executeDeletion } from './character-cleanup.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const plan = await planDeletion(root, { removed: true, olderBuilds: process.argv.includes('--older-builds') });
await fs.mkdir(path.join(root, 'artifacts'), { recursive: true });
await fs.writeFile(path.join(root, 'artifacts/character-cleanup-plan.json'), JSON.stringify(plan, null, 2) + '\n');
console.log(JSON.stringify({ mode: process.argv.includes('--execute') ? 'execute' : 'preview', characters: plan.characters.map(c => c.name),
  keeperCount: plan.keepers.length, files: plan.files.length, gib: +(plan.bytes / 1024 ** 3).toFixed(2), olderBuilds: plan.olderBuilds, directories: plan.directories }));
if (process.argv.includes('--execute')) {
  const report = await executeDeletion(plan);
  await fs.writeFile(path.join(root, 'artifacts/character-cleanup-report.json'), JSON.stringify(report, null, 2) + '\n');
  console.log(JSON.stringify({ status: report.status, characters: report.characters.length, files: report.files.length, gib: +(report.bytes / 1024 ** 3).toFixed(2), verifiedKeptFiles: report.verifiedKeptFiles }));
}
