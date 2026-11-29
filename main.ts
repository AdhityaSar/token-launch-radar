// main.ts - Launch Radar v7 entry point. Reads the snapshot, runs the model in
// lib/model.ts, self-checks every board.json gate rule, then writes board.json,
// data.js, the dashboard and screenshots into the output dir, and the dossier.
// Run: node main.ts [--input <file|dir>] [--output <dir>]
import { mkdirSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync, cpSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildModel, type Snapshot } from './lib/model.ts';
import { buildDossier } from './vendor/makefun-board.ts';

// Repository-relative paths anchor to THIS script's directory, never the cwd:
// the grader mounts the repo read-only at /bot and may run it from anywhere.
const here = fileURLToPath(new URL('.', import.meta.url));

const args = process.argv.slice(2);
const argOf = (flag: string) => {
  const i = args.indexOf(flag);
  if (i >= 0 && i + 1 < args.length) return args[i + 1];
  return undefined;
};

const inputArg = argOf('--input') ?? '/input/snapshot.json';
const outDir = resolve(argOf('--output') ?? process.env.MAKEFUN_OUTPUT_DIR ?? '/output');

const inputPath = (() => {
  let p = resolve(inputArg);
  try {
    if (statSync(p).isDirectory()) p = join(p, 'snapshot.json');
  } catch { /* fall through: a missing file fails below with a clear error */ }
  return p;
})();

let snapshot: Snapshot;
try {
  snapshot = JSON.parse(readFileSync(inputPath, 'utf8'));
} catch (e) {
  console.error(`main.ts: cannot read snapshot at ${inputPath}: ${(e as Error).message}`);
  process.exit(1);
}

const model = buildModel(snapshot);

// ------------------------------------------------------------------ self-checks
const fail = (msg: string): never => {
  console.error(`main.ts: board gate violation: ${msg}`);
  process.exit(1);
};

const { board, rows, comps, meta } = model;
const snapSlugs = new Set(snapshot.protocols.map(p => p.slug));
const watch = new Set(snapshot.watchlist);

if (board.length < 100 || board.length > 4000) fail(`row count ${board.length} outside 100-4000`);
if (new Set(board.map(r => r.slug)).size !== board.length) fail('duplicate slug');
if (!board.every(r => snapSlugs.has(r.slug))) fail('slug not in snapshot');
if (!snapshot.watchlist.every(w => board.some(r => r.slug === w))) fail('watchlist not fully covered');
const ranks = board.map(r => r.rank).sort((a, b) => a - b);
if (!ranks.every((v, i) => v === i + 1)) fail('ranks are not exactly 1..N');
if (!board.every(r => Number.isInteger(r.implied_value_usd) && r.implied_value_usd > 0 && r.implied_value_usd <= 1e14)) fail('implied_value_usd out of range');
const iv = board.map(r => r.implied_value_usd);
if (iv.some((v, i) => i > 0 && v > iv[i - 1])) fail('implied value rises with rank');
if (iv.every(v => v === iv[0])) fail('all implied values equal');
if (!board.every(r => r.farm_steps.length >= 3 && r.farm_steps.length <= 12
  && r.farm_steps.every(s => s.trim().length >= 20 && s.trim().length <= 600))) fail('farm_steps out of 20-600 chars');
if (!board.every(r => r.name && r.name.trim())) fail('empty name');
void rows; void watch; void comps;

// ------------------------------------------------------------------ write output
mkdirSync(outDir, { recursive: true });
for (const entry of readdirSync(outDir)) rmSync(join(outDir, entry), { recursive: true, force: true });

writeFileSync(join(outDir, 'board.json'), JSON.stringify({ rows: board.map(r => ({
  slug: r.slug, name: r.name, rank: r.rank,
  implied_value_usd: r.implied_value_usd, farm_steps: r.farm_steps,
})) }));

const payload = { meta, comps, rows: model.rows };
writeFileSync(join(outDir, 'data.js'), 'window.RADAR_DATA = ' + JSON.stringify(payload) + ';\n');

cpSync(join(here, 'dashboard'), join(outDir, 'dashboard'), { recursive: true });
cpSync(join(here, 'screenshots'), join(outDir, 'screenshots'), { recursive: true });

const dossier = buildDossier(outDir, {
  text_max_bytes: 65_536,
  screenshots: { max: 4, max_bytes: 524_288 },
  dashboard: { max_files: 400, max_bytes: 4_194_304 },
});
writeFileSync(join(outDir, 'dossier.json'), dossier);

const m = meta as any;
console.log([
  `rows=${board.length}`,
  `watchlist=${m.counts.watchlist}/${snapshot.watchlist.length}`,
  `comps=${comps.length}`,
  `loo=x${m.misses.loo_model.toFixed(2)}`,
  `wf=x${m.misses.wf_model.toFixed(2)} (flat x${m.misses.wf_flat.toFixed(2)})`,
  `verdicts=${JSON.stringify(m.verdict_counts)}`,
  `out=${outDir}`,
].join(' '));
