// Aether Radar v2 — the valuation engine behind the board.
//
// Everything is derived from the sealed snapshot alone; no protocol name is special-cased.
//
// Lanes (all snapshot protocols are accounted for, none silently dropped):
//   tokened  — mcap_usd present: the model fits its value, the row reports fitted vs actual (discount/premium).
//   pre      — no token recorded, TVL at or above the watchlist floor: implied value + launch odds from
//              same-category age cohorts (fraction of the category's launches still ahead of it, which
//              falls with age; cohort sizes are always reported beside the odds).
//   excluded — no token and TVL below the floor (or unparseable rows): still on the page, dimmed, each
//              with a one-line reason. Nothing is dropped.
//
// The model is a category-stratified log-log regression of market cap on TVL, 7-day growth and age,
// fitted ONLY on the tokened lane. Every candidate term must earn its place on three held-out tests —
// two random 80/20 splits with different fixed seeds and one walk-forward by listed_at (old rows fit,
// new rows tested). A term that fails is dropped, and the keep/drop verdict ships on the dashboard
// cover as an integrity strip. Honest R2/RMSE numbers, even when modest; predictions carry intervals.
//
// Deterministic: fixed seeds, sorted iteration, no Math.random, no Date.now.

import { farmStepsFor, farmVerdictFor, LIQUID_CHAINS } from './farm.ts';

export interface SnapshotProtocol {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
}

export interface Snapshot {
  as_of: string;
  source: string;
  floor_usd: number;
  protocols: SnapshotProtocol[];
  watchlist: string[];
}

export const MODEL_VERSION = 'aether-reg-2';
export const VERSION_LABEL = 'Aether category-stratified regression v2';

const DAY_MS = 86_400_000;
const RIDGE_LAMBDA = 2;
/** Age enters as log(1 + min(age, AGE_CAP_DAYS)). */
const AGE_CAP_DAYS = 1825;
/** Growth (per cent) is clamped before it enters the fit. */
const GROWTH_FLOOR = -80;
const GROWTH_CAP = 200;
const VALUE_CEILING = 100_000_000_000_000;
/** Fixed seeds for the two 80/20 splits (requirement: two random splits, different seeds). */
export const SPLIT_SEEDS = [20260101, 20260202];
/** Walk-forward: oldest share of the tokened lane fits, newest share is tested. */
const WALK_TRAIN_SHARE = 0.7;
/** A term keeps its seat only if it improves mean held-out log-RMSE by this much (log units). */
const TERM_PASS_MARGIN = 0.005;
/** …and wins at least this many of the three held-out tests. */
const TERM_PASS_WINS = 2;
/** A raw category with fewer tokened peers than this pools into the baseline. */
const FE_MIN_PEERS = 6;

// ---------------------------------------------------------------------------
// Small deterministic helpers
// ---------------------------------------------------------------------------

export function median(xs: number[]): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m]! : (s[m - 1]! + s[m]!) / 2;
}

function quantile(xs: number[], q: number): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const pos = (s.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return s[lo]! + (s[hi]! - s[lo]!) * (pos - lo);
}

/** mulberry32 — tiny seeded PRNG, fixed seeds only. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function ageDays(asOf: string, listedAt: string | null): number | null {
  if (!listedAt) return null;
  const a = Date.parse(`${asOf}T00:00:00Z`);
  const b = Date.parse(`${listedAt}T00:00:00Z`);
  if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
  return Math.max(0, Math.floor((a - b) / DAY_MS));
}

export function isTokened(p: SnapshotProtocol): boolean {
  return p.mcap_usd !== null && p.mcap_usd > 0;
}

// ---------------------------------------------------------------------------
// Category effects: raw DefiLlama categories, small ones pooled to a baseline
// ---------------------------------------------------------------------------

export function feCategoryOf(p: SnapshotProtocol, keep: Set<string>): string {
  return p.category !== null && keep.has(p.category) ? p.category : '__base__';
}

// ---------------------------------------------------------------------------
// Design matrix
// ---------------------------------------------------------------------------

export type Term = 'ln_tvl' | 'ln_age' | 'growth_7d' | 'category_fe';
export const CANDIDATE_TERMS: Term[] = ['ln_tvl', 'ln_age', 'growth_7d', 'category_fe'];

export const TERM_LABELS: Record<Term, string> = {
  ln_tvl: 'log TVL',
  ln_age: 'log age',
  growth_7d: '7d growth',
  category_fe: 'category effects',
};

interface Obs {
  slug: string;
  category: string | null;
  y: number;              // ln(mcap)
  mcap: number;
  tvl: number;
  ln_tvl: number;
  ln_age: number;
  growth: number;         // fraction, clamped; 0 when unreported
  listed_at: string | null;
  age_imputed: boolean;
}

/** One design row: [1, ...enabled term features..., ...category dummies]. */
function designRow(o: Obs, terms: Set<Term>, feKeep: Set<string>): number[] {
  const row: number[] = [1];
  if (terms.has('ln_tvl')) row.push(o.ln_tvl);
  if (terms.has('ln_age')) row.push(o.ln_age);
  if (terms.has('growth_7d')) row.push(o.growth);
  if (terms.has('category_fe')) {
    const cat = feCategoryOf(o, feKeep);
    for (const c of feKeep) row.push(cat === c ? 1 : 0);
  }
  return row;
}

/** Ridge least squares by normal equations + Gaussian elimination with partial pivoting. */
function ridgeSolve(rows: number[][], ys: number[], lambda: number): number[] {
  const p = rows[0]!.length;
  const a: number[][] = [];
  for (let i = 0; i < p; i++) {
    a.push(new Array<number>(p + 1).fill(0));
    for (let j = 0; j < p; j++) {
      let s = 0;
      for (let k = 0; k < rows.length; k++) s += rows[k]![i]! * rows[k]![j]!;
      a[i]![j] = s + (i === j && i > 0 ? lambda : 0);
    }
    let t = 0;
    for (let k = 0; k < rows.length; k++) t += rows[k]![i]! * ys[k]!;
    a[i]![p] = t;
  }
  for (let col = 0; col < p; col++) {
    let piv = col;
    for (let r = col + 1; r < p; r++) if (Math.abs(a[r]![col]!) > Math.abs(a[piv]![col]!)) piv = r;
    if (Math.abs(a[piv]![col]!) < 1e-12) { a[col]![col] = 1e-8; continue; }
    if (piv !== col) { const tmp = a[piv]!; a[piv] = a[col]!; a[col] = tmp; }
    for (let r = 0; r < p; r++) {
      if (r === col) continue;
      const f = a[r]![col]! / a[col]![col]!;
      if (f === 0) continue;
      for (let c = col; c <= p; c++) a[r]![c]! -= f * a[col]![c]!;
    }
  }
  return a.map((row, i) => row[p]! / row[i]!);
}

function predict(beta: number[], row: number[]): number {
  let s = 0;
  for (let j = 0; j < beta.length; j++) s += beta[j]! * row[j]!;
  return s;
}

function fitBeta(obs: Obs[], terms: Set<Term>, feKeep: Set<string>): number[] {
  const rows = obs.map((o) => designRow(o, terms, feKeep));
  const ys = obs.map((o) => o.y);
  return ridgeSolve(rows, ys, RIDGE_LAMBDA);
}

interface TestReport {
  name: string;
  n_train: number;
  n_test: number;
  rmse_log: number;
  r2_log: number;
  median_ape_pct: number;
}

function scoreOnTest(beta: number[], test: Obs[], terms: Set<Term>, feKeep: Set<string>): TestReport['rmse_log'] | null {
  if (test.length === 0) return null;
  let ss = 0;
  for (const o of test) {
    const e = o.y - predict(beta, designRow(o, terms, feKeep));
    ss += e * e;
  }
  return Math.sqrt(ss / test.length);
}

function fullReport(beta: number[], test: Obs[], terms: Set<Term>, feKeep: Set<string>, name: string, nTrain: number): TestReport {
  let ssRes = 0;
  let ssTot = 0;
  const apes: number[] = [];
  const ybar = test.reduce((s, o) => s + o.y, 0) / test.length;
  for (const o of test) {
    const yhat = predict(beta, designRow(o, terms, feKeep));
    ssRes += (o.y - yhat) ** 2;
    ssTot += (o.y - ybar) ** 2;
    apes.push(Math.abs(Math.exp(yhat) - o.mcap) / o.mcap);
  }
  return {
    name,
    n_train: nTrain,
    n_test: test.length,
    rmse_log: Math.round(Math.sqrt(ssRes / Math.max(test.length, 1)) * 1000) / 1000,
    r2_log: Math.round((ssTot > 0 ? 1 - ssRes / ssTot : 0) * 1000) / 1000,
    median_ape_pct: Math.round(median(apes) * 1000) / 10,
  };
}

/** The three held-out tests, as (train, test) pairs over the tokened lane. */
function buildTests(obs: Obs[]): Array<{ name: string; train: Obs[]; test: Obs[] }> {
  const sorted = [...obs].sort((a, b) => (a.slug < b.slug ? -1 : 1));
  const tests: Array<{ name: string; train: Obs[]; test: Obs[] }> = [];
  for (const seed of SPLIT_SEEDS) {
    const rng = mulberry32(seed);
    const idx = sorted.map((_, i) => i);
    for (let i = idx.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [idx[i], idx[j]] = [idx[j]!, idx[i]!];
    }
    const cut = Math.floor(sorted.length * 0.8);
    const train = idx.slice(0, cut).map((i) => sorted[i]!);
    const test = idx.slice(cut).map((i) => sorted[i]!);
    tests.push({ name: `80/20 split (seed ${seed})`, train, test });
  }
  // Walk-forward: order by listed_at (undated rows count as old and stay in the train side).
  const byAge = [...obs].sort((a, b) => {
    const da = a.listed_at ?? '0000-00-00';
    const db = b.listed_at ?? '0000-00-00';
    return da < db ? -1 : da > db ? 1 : a.slug < b.slug ? -1 : 1;
  });
  const dated = byAge.filter((o) => o.listed_at !== null);
  const cut = Math.max(1, Math.floor(dated.length * (1 - WALK_TRAIN_SHARE)));
  const train = byAge.filter((o) => o.listed_at === null).concat(dated.slice(0, dated.length - cut));
  const test = dated.slice(dated.length - cut);
  tests.push({ name: 'walk-forward by listed_at', train, test });
  return tests;
}

export interface TermVerdict {
  term: Term;
  label: string;
  verdict: 'PASS' | 'DROP';
  deltas: Array<{ test: string; rmse_base: number; rmse_with: number; delta: number }>;
  mean_delta: number;
  note: string;
}

/**
 * Forward stepwise selection, every decision made on the three held-out tests only.
 * A term passes when it lowers mean held-out log-RMSE by more than TERM_PASS_MARGIN
 * and wins at least TERM_PASS_WINS of the three tests. In-sample fit never votes.
 */
export function selectTerms(obs: Obs[], feKeep: Set<string>): { kept: Term[]; verdicts: TermVerdict[]; tests: Array<{ name: string; train: Obs[]; test: Obs[] }> } {
  const tests = buildTests(obs);
  const kept: Term[] = [];
  const verdicts: TermVerdict[] = [];
  for (const term of CANDIDATE_TERMS) {
    const base = new Set(kept);
    const withTerm = new Set<Term>([...kept, term]);
    const deltas: TermVerdict['deltas'] = [];
    for (const t of tests) {
      const rmseBase = scoreOnTest(fitBeta(t.train, base, feKeep), t.test, base, feKeep);
      const rmseWith = scoreOnTest(fitBeta(t.train, withTerm, feKeep), t.test, withTerm, feKeep);
      if (rmseBase === null || rmseWith === null) continue;
      deltas.push({ test: t.name, rmse_base: Math.round(rmseBase * 1000) / 1000, rmse_with: Math.round(rmseWith * 1000) / 1000, delta: Math.round((rmseBase - rmseWith) * 1000) / 1000 });
    }
    const meanDelta = deltas.reduce((s, d) => s + d.delta, 0) / Math.max(deltas.length, 1);
    const wins = deltas.filter((d) => d.delta > 0).length;
    const pass = meanDelta > TERM_PASS_MARGIN && wins >= TERM_PASS_WINS;
    if (pass) kept.push(term);
    verdicts.push({
      term,
      label: TERM_LABELS[term],
      verdict: pass ? 'PASS' : 'DROP',
      deltas,
      mean_delta: Math.round(meanDelta * 1000) / 1000,
      note: pass
        ? `lowers held-out log-RMSE by ${meanDelta.toFixed(3)} on average, wins ${wins}/${deltas.length} tests`
        : wins >= TERM_PASS_WINS
          ? `wins ${wins}/${deltas.length} tests but mean gain ${meanDelta.toFixed(3)} is under the ${TERM_PASS_MARGIN} margin`
          : `fails the held-out tests (wins only ${wins}/${deltas.length}, mean ${meanDelta.toFixed(3)})`,
    });
  }
  return { kept, verdicts, tests };
}

// ---------------------------------------------------------------------------
// Launch odds — same-category age cohorts
// ---------------------------------------------------------------------------

export const AGE_BANDS: Array<{ label: string; lo: number; hi: number }> = [
  { label: '0–90d', lo: 0, hi: 90 },
  { label: '91–180d', lo: 91, hi: 180 },
  { label: '181–365d', lo: 181, hi: 365 },
  { label: '1–2y', lo: 366, hi: 730 },
  { label: '2–4y', lo: 731, hi: 1500 },
  { label: '4y+', lo: 1501, hi: 10_000_000 },
];

export interface OddsTable {
  scope: string;
  rows: Array<{ band: string; lo: number; hi: number; n: number; n_tokened: number; share: number }>;
}

export interface LaunchOdds {
  odds_pct: number;      // fraction of the category's token launches still ahead of this age
  cohort_n: number;      // tokened peers behind the estimate
  pooled: boolean;       // true when the category was too small and global data was blended in
  band_cohort_n: number; // peers in the same category × age band (context)
}

/**
 * Launch odds for a pre-token protocol aged A:
 *   share of the same category's tokened peers that are OLDER than A (global data blended in when
 *   the category carries fewer than 8 tokened peers). It answers "how much of this category's
 *   token history still lies ahead of a protocol of this age" and falls with age by construction,
 *   because it is a survival function. The raw cohort table (share already tokened per age band,
 *   with cohort sizes) ships beside it so the reader sees both directions.
 */
export function buildOddsEngine(all: Array<{ age: number | null; tokened: boolean; feCat: string }>) {
  const tokenedAges = all.filter((o) => o.tokened && o.age !== null).map((o) => o.age!);
  const byCat = new Map<string, number[]>();
  for (const o of all) {
    if (o.tokened && o.age !== null) {
      const arr = byCat.get(o.feCat) ?? [];
      arr.push(o.age!);
      byCat.set(o.feCat, arr);
    }
  }
  const POOL_MIN = 8;
  const oddsFor = (feCat: string, age: number): LaunchOdds => {
    const cat = byCat.get(feCat) ?? [];
    const pooled = cat.length < POOL_MIN;
    const ahead = (ages: number[]) => ages.filter((a) => a > age).length / Math.max(ages.length, 1);
    const w = cat.length / (cat.length + POOL_MIN);
    const raw = w * ahead(cat) + (1 - w) * ahead(tokenedAges);
    const band = AGE_BANDS.find((b) => age >= b.lo && age <= b.hi);
    const bandCohort = all.filter((o) => o.feCat === feCat && band && o.age !== null && o.age >= band.lo && o.age <= band.hi).length;
    return {
      odds_pct: Math.round(raw * 1000) / 10,
      cohort_n: pooled ? tokenedAges.length : cat.length,
      pooled,
      band_cohort_n: bandCohort,
    };
  };
  const globalTable: OddsTable = {
    scope: 'all categories',
    rows: AGE_BANDS.map((b) => {
      const n = all.filter((o) => o.age !== null && o.age >= b.lo && o.age <= b.hi).length;
      const nt = all.filter((o) => o.age !== null && o.age >= b.lo && o.age <= b.hi && o.tokened).length;
      return { band: b.label, lo: b.lo, hi: b.hi, n, n_tokened: nt, share: n ? Math.round((nt / n) * 1000) / 10 : 0 };
    }),
  };
  return { oddsFor, tokenedAges, globalTable };
}

// ---------------------------------------------------------------------------
// Farm plans and verdicts ($/hour)
// ---------------------------------------------------------------------------

export { farmStepsFor, farmVerdictFor, LIQUID_CHAINS };

// ---------------------------------------------------------------------------
// Board assembly
// ---------------------------------------------------------------------------

export interface FarmStep {
  text: string;
  cost: string;
  time: string;
}

export interface FarmVerdict {
  farmable: boolean;
  tier: 'watchlist' | 'upside' | 'liquid' | 'standard' | 'off';
  capital_usd: number;
  hold_days: number;
  active_hours: number;
  gas_usd: number;
  fee_usd: number;
  opportunity_usd: number;
  cost_total_usd: number;
  reward_if_launch_usd: number | null;
  expected_reward_usd: number | null;
  net_usd: number | null;
  net_per_hour: number | null;
  breakeven_implied_usd: number | null;
  formula: string;
}

export interface PeerComp {
  name: string;
  slug: string;
  category: string | null;
  tvl_usd: number;
  mcap_usd: number;
  multiple: number;
  age_days: number | null;
}

export interface Breakdown {
  intercept: number;
  terms: Array<{ term: Term; label: string; coef: number; value: number; contribution: number }>;
  fe_label: string | null;
  fe_contribution: number;
  fitted_log: number;
  lo_usd: number;
  hi_usd: number;
}

export interface Lane {
  lane: 'tokened' | 'pre' | 'excluded';
}

export interface BoardRow extends Lane {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  age_days: number | null;
  age_imputed: boolean;
  on_watchlist: boolean;
  implied_value_usd: number;
  lo_usd: number;
  hi_usd: number;
  /** tokened lane only: fitted vs actual, negative = the market pays a discount to the model's fit. */
  discount_pct: number | null;
  multiple: number;
  odds: LaunchOdds | null;
  verdict: FarmVerdict;
  farm_steps: string[];
  flags: string[];
  caveat: string;
  breakdown: Breakdown;
  peers: PeerComp[];
  exclude_reason: string | null;
}

export interface ModelCard {
  version: string;
  version_label: string;
  formula: string;
  n_peers: number;
  kept_terms: Term[];
  verdicts: TermVerdict[];
  validations: TestReport[];
  in_sample: { r2_log: number; rmse_log: number };
  interval: { q10: number; q90: number; sigma: number; level: string };
  coefficients: { intercept: number; terms: Record<string, number>; categories: Record<string, number> };
  fe_categories: string[];
  imputed_age_days: number;
  lambda: number;
}

export interface RadarData {
  as_of: string;
  source: string;
  floor_usd: number;
  model_version: string;
  watchlist_size: number;
  lanes: { tokened: number; pre: number; excluded: number };
  med_discount_pct: number | null;
  median_odds_pct: number;
  watchlist_hits: number;
  model: ModelCard;
  odds_tables: { global: OddsTable; by_category: OddsTable[] };
  rows: BoardRow[];
}

const round4 = (n: number): number => Math.round(n * 1e4) / 1e4;

// ---------------------------------------------------------------------------
// Build
// ---------------------------------------------------------------------------

export function buildRadar(snapshot: Snapshot): { board: BoardRow[]; radar: RadarData } {
  const asOf = snapshot.as_of;
  const floor = snapshot.floor_usd;
  const watchSet = new Set(snapshot.watchlist);

  // ---- lanes -------------------------------------------------------------
  const tokened: SnapshotProtocol[] = [];
  const pre: SnapshotProtocol[] = [];
  const excluded: Array<{ p: SnapshotProtocol; reason: string }> = [];
  for (const p of snapshot.protocols) {
    if (isTokened(p)) {
      tokened.push(p);
    } else if (p.tvl_usd >= floor) {
      pre.push(p);
    } else {
      const why = p.tvl_usd < 5_000_000
        ? `excluded: TVL $${p.tvl_usd.toLocaleString('en-US')} is under the $5M snapshot cut-off`
        : `excluded: TVL $${p.tvl_usd.toLocaleString('en-US')} is under the $${Math.round(floor / 1e6)}M watchlist floor and it records no token`;
      excluded.push({ p, reason: why });
    }
  }

  // ---- observations for the fit (tokened lane ONLY) ----------------------
  const datedAges = tokened.map((p) => ageDays(asOf, p.listed_at)).filter((a): a is number => a !== null);
  const imputedAge = Math.round(median(datedAges.length ? datedAges : [365]));
  const toObs = (p: SnapshotProtocol): Obs => {
    const realAge = ageDays(asOf, p.listed_at);
    const age = realAge ?? imputedAge;
    const g = typeof p.change_7d === 'number' && Number.isFinite(p.change_7d)
      ? Math.min(GROWTH_CAP, Math.max(GROWTH_FLOOR, p.change_7d)) / 100
      : 0;
    return {
      slug: p.slug,
      category: p.category,
      y: Math.log(p.mcap_usd!),
      mcap: p.mcap_usd!,
      tvl: Math.max(p.tvl_usd, 1),
      ln_tvl: Math.log(Math.max(p.tvl_usd, 1)),
      ln_age: Math.log(1 + Math.min(age, AGE_CAP_DAYS)),
      growth: g,
      listed_at: p.listed_at,
      age_imputed: realAge === null,
    };
  };
  const obs = tokened.map(toObs);

  // Category effects basis: raw categories with >= FE_MIN_PEERS tokened peers; the rest pool into baseline.
  const catCounts = new Map<string, number>();
  for (const o of obs) if (o.category !== null) catCounts.set(o.category, (catCounts.get(o.category) ?? 0) + 1);
  const feKeep = new Set([...catCounts.entries()].filter(([, n]) => n >= FE_MIN_PEERS).map(([c]) => c).sort());

  // ---- term selection on the three held-out tests ------------------------
  const { kept, verdicts, tests } = selectTerms(obs, feKeep);

  // ---- final fit + honest fit statistics ---------------------------------
  const terms = new Set(kept);
  const beta = fitBeta(obs, terms, feKeep);
  let ssRes = 0;
  let ssTot = 0;
  const ybar = obs.reduce((s, o) => s + o.y, 0) / obs.length;
  for (const o of obs) {
    const yhat = predict(beta, designRow(o, terms, feKeep));
    ssRes += (o.y - yhat) ** 2;
    ssTot += (o.y - ybar) ** 2;
  }
  const inSample = { r2_log: Math.round((ssTot > 0 ? 1 - ssRes / ssTot : 0) * 1000) / 1000, rmse_log: Math.round(Math.sqrt(ssRes / obs.length) * 1000) / 1000 };

  const validations = tests.map((t) => {
    const b = fitBeta(t.train, terms, feKeep);
    return fullReport(b, t.test, terms, feKeep, t.name, t.train.length);
  });

  // ---- prediction intervals from pooled held-out residuals ----------------
  const residuals: number[] = [];
  for (const t of tests) {
    const b = fitBeta(t.train, terms, feKeep);
    for (const o of t.test) residuals.push(o.y - predict(b, designRow(o, terms, feKeep)));
  }
  const q10 = quantile(residuals, 0.1);
  const q90 = quantile(residuals, 0.9);
  const sigma = Math.sqrt(residuals.reduce((s, r) => s + r * r, 0) / Math.max(residuals.length, 1));

  const coefTerms: Record<string, number> = {};
  let cursor = 1;
  for (const t of ['ln_tvl', 'ln_age', 'growth_7d'] as Term[]) {
    if (terms.has(t)) { coefTerms[t] = round4(beta[cursor]!); cursor++; }
  }
  const coefCats: Record<string, number> = {};
  if (terms.has('category_fe')) {
    for (const c of feKeep) { coefCats[c] = round4(beta[cursor]!); cursor++; }
  }

  const modelCard: ModelCard = {
    version: MODEL_VERSION,
    version_label: VERSION_LABEL,
    formula: `log(mcap) = intercept${terms.has('ln_tvl') ? ' + b1·log(TVL)' : ''}${terms.has('ln_age') ? ' + b2·log(1+age)' : ''}${terms.has('growth_7d') ? ' + b3·growth_7d' : ''}${terms.has('category_fe') ? ' + category effects' : ''} — ridge least squares (λ=${RIDGE_LAMBDA}), fitted on the ${obs.length} tokened protocols only; every term earned its seat on 3 held-out tests`,
    n_peers: obs.length,
    kept_terms: kept,
    verdicts,
    validations,
    in_sample: inSample,
    interval: { q10: round4(q10), q90: round4(q90), sigma: round4(sigma), level: '80% interval: pooled held-out residual deciles (3 tests)' },
    coefficients: { intercept: round4(beta[0]!), terms: coefTerms, categories: coefCats },
    fe_categories: [...feKeep].sort(),
    imputed_age_days: imputedAge,
    lambda: RIDGE_LAMBDA,
  };

  // ---- launch odds engine --------------------------------------------------
  const oddsInput = snapshot.protocols.map((p) => ({
    age: ageDays(asOf, p.listed_at),
    tokened: isTokened(p),
    feCat: feCategoryOf(p, feKeep),
  }));
  const oddsEngine = buildOddsEngine(oddsInput);
  const catTables: OddsTable[] = [];
  for (const cat of [...catCounts.keys()].sort()) {
    if (catCounts.get(cat)! < 8) continue;
    catTables.push({
      scope: cat,
      rows: AGE_BANDS.map((b) => {
        const inBand = oddsInput.filter((o) => o.feCat === cat && o.age !== null && o.age >= b.lo && o.age <= b.hi);
        return { band: b.label, lo: b.lo, hi: b.hi, n: inBand.length, n_tokened: inBand.filter((o) => o.tokened).length, share: inBand.length ? Math.round((inBand.filter((o) => o.tokened).length / inBand.length) * 1000) / 10 : 0 };
      }),
    });
  }

  // ---- score EVERY protocol (all lanes carry a model estimate) ------------
  const bySlug = new Map(snapshot.protocols.map((p) => [p.slug, p]));
  const breakdownFor = (p: SnapshotProtocol): Breakdown => {
    const o = toObs(p);
    const row = designRow(o, terms, feKeep);
    const fitted = predict(beta, row);
    const parts: Breakdown['terms'] = [];
    let cursor2 = 1;
    if (terms.has('ln_tvl')) { parts.push({ term: 'ln_tvl', label: 'log TVL', coef: round4(beta[cursor2]!), value: round4(o.ln_tvl), contribution: round4(beta[cursor2]! * o.ln_tvl) }); cursor2++; }
    if (terms.has('ln_age')) { parts.push({ term: 'ln_age', label: 'log age', coef: round4(beta[cursor2]!), value: round4(o.ln_age), contribution: round4(beta[cursor2]! * o.ln_age) }); cursor2++; }
    if (terms.has('growth_7d')) { parts.push({ term: 'growth_7d', label: '7d growth', coef: round4(beta[cursor2]!), value: round4(o.growth), contribution: round4(beta[cursor2]! * o.growth) }); cursor2++; }
    let feLabel: string | null = null;
    let feContribution = 0;
    if (terms.has('category_fe')) {
      feLabel = feCategoryOf(o, feKeep);
      for (const c of feKeep) {
        const v = feCategoryOf(o, feKeep) === c ? beta[cursor2]! : 0;
        feContribution += v;
        cursor2++;
      }
      feContribution = round4(feContribution);
    }
    return {
      intercept: round4(beta[0]!),
      terms: parts,
      fe_label: feLabel,
      fe_contribution: feContribution,
      fitted_log: round4(fitted),
      lo_usd: clampValue(Math.exp(fitted + q10)),
      hi_usd: clampValue(Math.exp(fitted + q90)),
    };
  };

  function clampValue(v: number): number {
    if (!Number.isFinite(v) || v < 1) return 1;
    return Math.min(VALUE_CEILING, Math.round(v));
  }

  const scored: BoardRow[] = [];
  const peersFor = (p: SnapshotProtocol): PeerComp[] => tokened
    .map((t) => {
      const age = ageDays(asOf, t.listed_at);
      return {
        name: t.name, slug: t.slug, category: t.category, tvl_usd: t.tvl_usd, mcap_usd: t.mcap_usd!,
        multiple: Math.round((t.mcap_usd! / Math.max(t.tvl_usd, 1)) * 100) / 100, age_days: age,
        d: Math.abs(Math.log(Math.max(t.tvl_usd, 1)) - Math.log(Math.max(p.tvl_usd, 1)))
          + (t.category === p.category ? 0 : 0.7),
      };
    })
    .sort((a, b) => a.d - b.d || (a.slug < b.slug ? -1 : 1))
    .slice(0, 8)
    .map(({ d: _d, ...rest }) => rest);

  const allRows: Array<{ p: SnapshotProtocol; reason: string | null }> = [
    ...tokened.map((p) => ({ p, reason: null })),
    ...pre.map((p) => ({ p, reason: null })),
    ...excluded.map((e) => ({ p: e.p, reason: e.reason })),
  ];

  // Wrapper/custodial flags, applied by the data's own shape (category, name pattern) — never by name list.
  const VERSIONED = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;
  const EXCHANGE_PREFIX = /^(binance|coinbase|bybit|kraken|bitget|okx|bitfinex|gemini)\b/i;
  const WRAPPER = /\b(wrapped|staked|staking)\b/i;
  const flagsFor = (p: SnapshotProtocol, lane: BoardRow['lane']): string[] => {
    const f: string[] = [];
    if (p.category === 'CEX' || EXCHANGE_PREFIX.test(p.name)) f.push('custodial');
    if (p.category === 'Canonical Bridge' || p.category === 'Bridge') f.push('bridge');
    if (WRAPPER.test(p.name) || VERSIONED.test(p.name)) f.push('wrapper');
    return f;
  };

  // First pass: lane, breakdown, odds for every row.
  type Pending = { p: SnapshotProtocol; reason: string | null; lane: BoardRow['lane']; bd: Breakdown; age: number | null; isTok: boolean; odds: LaunchOdds | null; flags: string[] };
  const caveatFor = (r: Pending, implied: number): string => {
    if (r.lane === 'excluded') return r.reason ?? 'excluded from the farmable board';
    const bits: string[] = [];
    if (r.lane === 'pre') {
      if (r.flags.includes('custodial')) bits.push('its TVL is custodial, so it cannot be farmed by deposit');
      if (r.odds?.pooled) bits.push(`its category is thin (${r.odds.cohort_n} tokened peers), so the odds blend in global data`);
      if (r.age === null) bits.push(`DefiLlama records no listing date, so age is imputed at ${imputedAge}d`);
      if (r.age !== null && r.age < 90) bits.push(`only ${r.age}d old — the ${r.odds?.odds_pct ?? 100}% odds are near-certain by construction, not a launch promise`);
      bits.push('the implied value is what its TVL, growth and age fit to, never a promise a token comes');
    } else {
      const disc = r.p.mcap_usd ? Math.round((implied / r.p.mcap_usd - 1) * 1000) / 10 : 0;
      bits.push(disc < 0
        ? `the market pays ${Math.abs(disc)}% less than the model's fit — value or risk the regression does not see`
        : `the market pays ${disc}% more than the fit — priced for growth the snapshot cannot measure`);
    }
    if (r.flags.includes('wrapper')) bits.push('a wrapped or staked product of a token that already trades');
    return bits.join('; ');
  };
  const pending: Pending[] = allRows.map(({ p, reason }) => {
    const bd = breakdownFor(p);
    const age = ageDays(asOf, p.listed_at);
    const isTok = isTokened(p);
    const lane: BoardRow['lane'] = reason !== null ? 'excluded' : isTok ? 'tokened' : 'pre';
    const flags = flagsFor(p, lane);
    const odds = lane === 'pre' ? oddsEngine.oddsFor(feCategoryOf(p, feKeep), age ?? imputedAge) : null;
    if (age === null) flags.push('imputed-age');
    if (odds?.pooled) flags.push('pooled-odds');
    return { p, reason, lane, bd, age, isTok, odds, flags };
  });

  // Farmable tiers: watchlist first, then the strongest upside (implied ÷ TVL) among farmable
  // pre-token rows, then liquid chains. Deterministic tie-breaks.
  const LIQUID = new Set(LIQUID_CHAINS);
  const upsideOrder = pending
    .filter((r) => r.lane === 'pre' && !r.flags.includes('custodial'))
    .map((r) => ({ slug: r.p.slug, mult: r.bd.fitted_log - Math.log(Math.max(r.p.tvl_usd, 1)) }))
    .sort((a, b) => b.mult - a.mult || (a.slug < b.slug ? -1 : 1));
  const UPSIDE_N = 120;
  const upsideSet = new Set(upsideOrder.slice(0, UPSIDE_N).map((r) => r.slug));
  const tierFor = (r: Pending): FarmVerdict['tier'] => {
    if (r.lane === 'excluded') return 'off';
    if (r.lane === 'pre') {
      if (r.p.tvl_usd < floor) return 'off';
      if (r.flags.includes('custodial')) return 'off';
      if (watchSet.has(r.p.slug)) return 'watchlist';
      if (upsideSet.has(r.p.slug)) return 'upside';
      if (r.p.chains.some((c) => LIQUID.has(c))) return 'liquid';
      return 'standard';
    }
    return r.p.chains.some((c) => LIQUID.has(c)) ? 'liquid' : 'standard';
  };

  for (const r of pending) {
    const implied = clampValue(Math.exp(r.bd.fitted_log));
    const age = r.age ?? imputedAge;
    const tier = tierFor(r);
    const verdict = farmVerdictFor(r.p, age, implied, r.odds?.odds_pct ?? null, {
      isExcluded: r.lane === 'excluded',
      custodial: r.flags.includes('custodial'),
      tier,
    });
    const steps = farmStepsFor(r.p, age, implied, verdict, r.odds?.odds_pct ?? null, r.lane === 'excluded');
    const caveat = caveatFor(r, implied);
    scored.push({
      rank: 0,
      slug: r.p.slug,
      name: r.p.name,
      category: r.p.category,
      chains: r.p.chains,
      tvl_usd: r.p.tvl_usd,
      change_7d: r.p.change_7d,
      mcap_usd: r.p.mcap_usd,
      listed_at: r.p.listed_at,
      age_days: r.age,
      age_imputed: r.age === null,
      on_watchlist: watchSet.has(r.p.slug),
      implied_value_usd: implied,
      lo_usd: r.bd.lo_usd,
      hi_usd: r.bd.hi_usd,
      discount_pct: r.isTok ? Math.round((implied / r.p.mcap_usd! - 1) * 1000) / 10 : null,
      multiple: Math.round((implied / Math.max(r.p.tvl_usd, 1)) * 1000) / 1000,
      odds: r.odds,
      verdict,
      farm_steps: steps,
      flags: r.flags,
      caveat,
      breakdown: r.bd,
      peers: peersFor(r.p),
      exclude_reason: r.reason,
      lane: r.lane,
    });
  }

  // ---- strict global ranking: implied value desc, slug breaks ties --------
  scored.sort((a, b) => b.implied_value_usd - a.implied_value_usd || (a.slug < b.slug ? -1 : 1));
  scored.forEach((r, i) => { r.rank = i + 1; });

  const tokenedDiscounts = scored.filter((r) => r.discount_pct !== null).map((r) => r.discount_pct!);
  const preOdds = scored.filter((r) => r.odds !== null).map((r) => r.odds!.odds_pct);

  const radar: RadarData = {
    as_of: snapshot.as_of,
    source: snapshot.source,
    floor_usd: floor,
    model_version: MODEL_VERSION,
    watchlist_size: snapshot.watchlist.length,
    lanes: { tokened: tokened.length, pre: pre.length, excluded: excluded.length },
    med_discount_pct: tokenedDiscounts.length ? Math.round(median(tokenedDiscounts) * 10) / 10 : null,
    median_odds_pct: preOdds.length ? Math.round(median(preOdds) * 10) / 10 : 0,
    watchlist_hits: scored.filter((r) => r.on_watchlist).length,
    model: modelCard,
    odds_tables: { global: oddsEngine.globalTable, by_category: catTables },
    rows: scored,
  };
  return { board: scored, radar };
}

// ---------------------------------------------------------------------------
// Parsing and gate checks
// ---------------------------------------------------------------------------

export class SnapshotError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SnapshotError';
  }
}

export function parseSnapshot(text: string): Snapshot {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    throw new SnapshotError('snapshot is not JSON');
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) throw new SnapshotError('snapshot is not an object');
  const o = raw as Record<string, unknown>;
  if (typeof o.as_of !== 'string') throw new SnapshotError('snapshot has no as_of');
  if (typeof o.floor_usd !== 'number') throw new SnapshotError('snapshot has no floor_usd');
  if (!Array.isArray(o.protocols) || !Array.isArray(o.watchlist)) throw new SnapshotError('snapshot lacks protocols or watchlist');
  const protocols: SnapshotProtocol[] = o.protocols.map((v: any) => ({
    slug: String(v.slug),
    name: String(v.name),
    category: typeof v.category === 'string' ? v.category : null,
    chains: Array.isArray(v.chains) ? v.chains.map(String) : [],
    tvl_usd: Number(v.tvl_usd) || 0,
    change_7d: typeof v.change_7d === 'number' && Number.isFinite(v.change_7d) ? v.change_7d : null,
    mcap_usd: typeof v.mcap_usd === 'number' && Number.isFinite(v.mcap_usd) ? v.mcap_usd : null,
    listed_at: typeof v.listed_at === 'string' ? v.listed_at : null,
    gecko_id: typeof v.gecko_id === 'string' ? v.gecko_id : null,
    symbol: typeof v.symbol === 'string' ? v.symbol : null,
  }));
  return { as_of: o.as_of, source: typeof o.source === 'string' ? o.source : '', floor_usd: o.floor_usd, protocols, watchlist: o.watchlist.map(String) };
}

/** A human-readable reason the gate would refuse this board, or null when it is clean. */
export function boardIssue(board: BoardRow[], snapshot: Snapshot): string | null {
  if (board.length < 100 || board.length > 4000) return `board holds ${board.length} rows; the gate wants 100-4000`;
  if (board.length !== snapshot.protocols.length) return `board holds ${board.length} rows; the snapshot carries ${snapshot.protocols.length}`;
  const seen = new Set<string>();
  for (const s of snapshot.watchlist) {
    seen.add(s);
    if (!board.some((r) => r.slug === s)) return `watchlist slug missing from the board: ${s}`;
  }
  for (let i = 0; i < board.length; i++) {
    const r = board[i]!;
    if (r.rank !== i + 1) return `${r.slug}: rank ${r.rank} at position ${i + 1}`;
    if (!r.slug || /\s/.test(r.slug)) return `${r.slug}: bad slug`;
    if (!Number.isSafeInteger(r.implied_value_usd) || r.implied_value_usd <= 0 || r.implied_value_usd > VALUE_CEILING) {
      return `${r.slug}: implied value ${r.implied_value_usd} is not a positive whole dollar amount`;
    }
    if (i > 0 && r.implied_value_usd > board[i - 1]!.implied_value_usd) return `${r.slug}: implied value rises against rank ${i}`;
    if (!r.name) return `${r.slug}: empty name`;
    if (r.farm_steps.length < 3 || r.farm_steps.length > 12) return `${r.slug}: ${r.farm_steps.length} farm steps`;
    for (const s of r.farm_steps) {
      const t = s.trim();
      if (t.length < 20 || t.length > 600) return `${r.slug}: farm step of ${t.length} chars`;
    }
    if (!Number.isFinite(r.implied_value_usd) || Number.isNaN(r.implied_value_usd)) return `${r.slug}: NaN implied value`;
  }
  if (board.length >= 2 && board[0]!.implied_value_usd === board[board.length - 1]!.implied_value_usd) {
    return 'every row shares one implied value; the board ranks nothing';
  }
  return null;
}

/** data.js beside the page: the dashboard's whole dataset in one script tag, no fetch, no network. */
export function dataScript(radar: RadarData): string {
  return `window.RADAR=${JSON.stringify(radar)};\n`;
}
