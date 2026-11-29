// Variant lab — measures every candidate estimator of the v3 value model on the
// three held-out tests plus a leave-one-out diagnostic, and prints the table the
// README ships. Read-only with respect to the output tree.
//
//   node tools/lab.ts --input ../input/snapshot.json

import { parseSnapshot, buildObs, feCategories, selectTerms, runVariantLab, chooseConfig } from '../lib/model.ts';
import { readFileSync } from 'node:fs';

const argv = process.argv;
const i = argv.indexOf('--input');
const input = i >= 0 ? argv[i + 1]! : '../input/snapshot.json';
const snapshot = parseSnapshot(readFileSync(input, 'utf8'));

const tokened = snapshot.protocols.filter((p) => p.mcap_usd !== null && p.mcap_usd > 0);
const { obs } = buildObs(tokened, snapshot.as_of);
const { feKeep } = feCategories(obs);

// Term set fixed at the v2 winner so estimator variants are compared apples-to-apples.
const baseTerms = new Set(['ln_tvl', 'growth_7d', 'category_fe']);

console.log(`tokened obs: ${obs.length}, fe categories: ${feKeep.size}`);
const lab = runVariantLab(obs, feKeep, baseTerms);
console.log('\n== variant lab (terms fixed: ln_tvl + growth_7d + category_fe) ==');
console.log('name                        split1  split2  walkf   meanRMSE  walkR2    LOO');
for (const v of lab) {
  console.log(
    `${v.name.padEnd(26)} ${String(v.rmses[0]).padStart(6)}  ${String(v.rmses[1]).padStart(6)}  ${String(v.walk_rmse).padStart(6)}  ${String(v.mean_rmse).padStart(8)}  ${String(v.walk_r2).padStart(7)}  ${String(v.loo_rmse).padStart(6)}  ${v.verdict}`,
  );
}

// Term re-selection under each adopted config, and the chooser's own path.
const { config, adopted } = chooseConfig(obs, feKeep, baseTerms);
console.log(`\n== greedy chooser adopts: ${adopted.length ? adopted.join(', ') : 'nothing (base stays)'}`);
console.log(`final config: ${JSON.stringify(config)}`);
const sel = selectTerms(obs, feKeep, config);
console.log(`terms under final config: ${sel.kept.join(', ') || 'intercept only'}`);
for (const v of sel.verdicts) console.log(`  ${v.label}: ${v.verdict} (${v.note})`);
