// Aether Radar — entrypoint for the token-radar-01 bounty.
//
// What the program does, in order:
//   1. loads the sealed snapshot (--input <file|dir>, default /input),
//   2. fits the peer regression in lib/model.ts and builds the ranked board,
//   3. refuses its own output if any gate invariant is broken (coverage, ranks, monotonic values, farm steps),
//   4. writes board.json, data.js, then copies dashboard/ and screenshots/ into the output directory,
//   5. writes dossier.json through the vendored make.fun library — last, so it sees the final bytes.
//
// The grader mounts /output; outside it, MAKEFUN_OUTPUT_DIR (or --output) stands in:
//   mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input ../input/snapshot.json

import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { boardIssue, buildRadar, dataScript, parseSnapshot } from './lib/model.ts';
import { buildDossier } from './vendor/makefun-board.ts';

// Caps the scorer enforces; the text cap is what actually shapes the dossier bytes.
const TEXT_MAX_BYTES = 65_536;
const SCREENSHOT_CAPS = { max: 4, max_bytes: 524_288 };
const DASHBOARD_CAPS = { max_files: 400, max_bytes: 4_194_304 };
const IMAGE_NAME = /^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}$/;

const here = fileURLToPath(new URL('.', import.meta.url));

/** Value after --name, or --name=value, or the fallback. */
function flag(name: string, fallback: string): string {
  const argv = process.argv;
  const i = argv.indexOf(`--${name}`);
  if (i >= 0 && i + 1 < argv.length) return argv[i + 1]!;
  const inline = argv.find((a) => a.startsWith(`--${name}=`));
  return inline ? inline.slice(name.length + 3) : fallback;
}

function fail(message: string): never {
  process.stderr.write(`aether-radar: ${message}\n`);
  process.exit(1);
}

// -- 1. locate the snapshot --------------------------------------------------
const inputArg = flag('input', '/input');
const snapshotPath = inputArg.endsWith('.json') ? inputArg : join(inputArg, 'snapshot.json');
if (!existsSync(snapshotPath)) {
  process.stderr.write(`aether-radar: no snapshot at ${snapshotPath} — pass --input <snapshot.json|directory>\n`);
  process.exit(2);
}

// -- 2. fit the model and build the board ------------------------------------
const snapshot = parseSnapshot(readFileSync(snapshotPath, 'utf8'));
const { board, radar } = buildRadar(snapshot);

// -- 3. self-check against the gate's invariants before writing anything ------
const issue = boardIssue(board, snapshot);
if (issue !== null) fail(`the board breaks a gate rule: ${issue}`);

// -- 4. write the output tree -------------------------------------------------
const out = flag('output', process.env.MAKEFUN_OUTPUT_DIR ?? '/output');
mkdirSync(out, { recursive: true });
writeFileSync(join(out, 'board.json'), `${JSON.stringify({ rows: board })}\n`);
writeFileSync(join(out, 'data.js'), dataScript(radar));

/** Copy a directory's plain files (dotfiles skipped) into `to`; returns the copied names. */
function copyDir(from: string, to: string): string[] {
  if (!existsSync(from)) return [];
  mkdirSync(to, { recursive: true });
  const names: string[] = [];
  for (const name of readdirSync(from)) {
    if (name.startsWith('.')) continue;
    const src = join(from, name);
    if (!statSync(src).isFile()) continue;
    copyFileSync(src, join(to, name));
    names.push(name);
  }
  return names;
}

const dashFiles = copyDir(join(here, 'dashboard'), join(out, 'dashboard'));
const shotFiles = copyDir(join(here, 'screenshots'), join(out, 'screenshots'));

if (shotFiles.length < 3) fail(`screenshots/ holds ${shotFiles.length} images; the gate wants 3 (board, detail, filtered)`);
for (const name of shotFiles) {
  if (!IMAGE_NAME.test(name)) fail(`screenshots/${name}: names are letters, digits and . _ -, 1-128 chars`);
}

// -- 5. the dossier, last, from the finished output tree ----------------------
writeFileSync(
  join(out, 'dossier.json'),
  buildDossier(out, { text_max_bytes: TEXT_MAX_BYTES, screenshots: SCREENSHOT_CAPS, dashboard: DASHBOARD_CAPS }),
);

const watch = board.filter((r) => snapshot.watchlist.includes(r.slug)).length;
process.stdout.write(
  `aether-radar: ${snapshot.protocols.length} protocols read, ${snapshot.watchlist.length} watchlist slugs covered (${watch} on board), ${board.length} rows ranked\n` +
    `aether-radar: model ${radar.model.version} — ${radar.model.peer_count} peers, full-fit log R² ${radar.model.r2_log_full}, held-out ` +
    radar.model.folds.map((f) => `${f.fold}: MAPE ${f.mape_pct}% R² ${f.r2_log}`).join(' / ') +
    `\n` +
    `aether-radar: wrote ${join(out, 'board.json')}, data.js, dashboard/ (${dashFiles.length} files), screenshots/ (${shotFiles.length} images), dossier.json\n`,
);
