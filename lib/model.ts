// Aether Radar v7 — the valuation engine behind the board.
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

export const MODEL_VERSION = 'aether-reg-5';
export const VERSION_LABEL = 'Aether category-stratified regression v7';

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

/* =MODEL CARD: features, ridge solve, predict - the regression's arithmetic= */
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

/** Least squares (optionally ridge) by weighted normal equations + Gaussian elimination with partial pivoting. Per-column penalties. */
function ridgeSolve(rows: number[][], ys: number[], ws: number[], lambdas: number[]): number[] {
  const p = rows[0]!.length;
  const a: number[][] = [];
  for (let i = 0; i < p; i++) {
    a.push(new Array<number>(p + 1).fill(0));
    for (let j = 0; j < p; j++) {
      let s = 0;
      for (let k = 0; k < rows.length; k++) s += ws[k]! * rows[k]![i]! * rows[k]![j]!;
      a[i]![j] = s + (i === j ? lambdas[i]! : 0);
    }
    let t = 0;
    for (let k = 0; k < rows.length; k++) t += ws[k]! * rows[k]![i]! * ys[k]!;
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

// ---------------------------------------------------------------------------
// v3 estimation core: a FitConfig drives weighted ridge / Huber IRLS, with
// optional time-decay weights, winsorized targets and a log-TVL hinge term.
// Every knob is measured on the held-out tests before it earns a place.
// ---------------------------------------------------------------------------

export interface FitConfig {
  /** Huber-robust IRLS instead of plain least squares. */
  huber: boolean;
  /** Ridge penalty on non-intercept coefficients. */
  lambda: number;
  /** Extra ridge penalty applied to category-dummy columns only (partial pooling of the effects). */
  fe_lambda: number | null;
  /** Predict the log mcap/TVL ratio instead of log mcap (the TVL slope is pinned at 1). */
  ratio_target: boolean;
  /** Time-decay half-life in days (older peers weigh less); null = no decay. */
  decay_half_life_days: number | null;
  /** Winsorize the log-mcap target at the train set's 1st/99th percentiles. */
  winsor_y: boolean;
  /** Add a hinge feature max(0, log TVL − median log TVL of the train set). */
  hinge_tvl: boolean;
}

/* ==/MODEL CARD== */

export const BASE_CONFIG: FitConfig = { huber: false, lambda: 2, fe_lambda: null, ratio_target: false, decay_half_life_days: null, winsor_y: false, hinge_tvl: false };

/** The estimator choices that the variant lab tries, in fixed order (deterministic greedy selection). */
export const CONFIG_CANDIDATES: Array<{ name: string; patch: Partial<FitConfig> }> = [
  { name: 'huber-irls', patch: { huber: true } },
  { name: 'ridge-l1', patch: { lambda: 1 } },
  { name: 'ridge-l05', patch: { lambda: 0.5 } },
  { name: 'ridge-l025', patch: { lambda: 0.25 } },
  { name: 'ridge-l01', patch: { lambda: 0.1 } },
  { name: 'ridge-l0', patch: { lambda: 0 } },
  { name: 'fe-shrink-8', patch: { fe_lambda: 8 } },
  { name: 'fe-shrink-2', patch: { fe_lambda: 2 } },
  { name: 'ratio-target', patch: { ratio_target: true } },
  { name: 'winsor-y', patch: { winsor_y: true } },
  { name: 'decay-365d', patch: { decay_half_life_days: 365 } },
  { name: 'decay-730d', patch: { decay_half_life_days: 730 } },
  { name: 'hinge-tvl', patch: { hinge_tvl: true } },
];

/** A fitted model: coefficients plus the design function it must be predicted through. */
export interface Fitted {
  beta: number[];
  design: (o: Obs) => number[];
  predict: (o: Obs) => number;
}

const HUBER_C = 1.345;       // 95% efficiency at the Gaussian
const HUBER_ITERS = 40;
const HINGE_LABEL = 'TVL hinge';

function makeDesign(cfg: FitConfig, terms: Set<Term>, feKeep: Set<string>, hingeMed: number): (o: Obs) => number[] {
  return (o: Obs): number[] => {
    const row = designRow(o, terms, feKeep);
    if (cfg.hinge_tvl) row.push(Math.max(0, o.ln_tvl - hingeMed));
    return row;
  };
}

/* =MODEL CARD: fitModel - the estimator itself (Huber weights, FE shrinkage, no test leakage)= */
/**
 * Fit under a config. Train-set statistics (winsor bounds, hinge knot, decay
 * weights) are computed inside, from the train rows only — no test leakage.
 */
export function fitModel(cfg: FitConfig, train: Obs[], terms: Set<Term>, feKeep: Set<string>): Fitted {
  const hingeMed = cfg.hinge_tvl ? median(train.map((o) => o.ln_tvl)) : 0;
  const design = makeDesign(cfg, terms, feKeep, hingeMed);
  // Target: log mcap, or the log mcap/TVL ratio (the TVL slope is pinned at 1 and
  // added back at predict time). Winsorization applies to whichever target is live.
  const shift = (o: Obs): number => (cfg.ratio_target ? o.ln_tvl : 0);
  let yLo = -Infinity;
  let yHi = Infinity;
  if (cfg.winsor_y) {
    const ys = train.map((o) => o.y - shift(o)).sort((a, b) => a - b);
    yLo = quantile(ys, 0.01);
    yHi = quantile(ys, 0.99);
  }
  const yOf = (o: Obs): number => Math.min(yHi, Math.max(yLo, o.y - shift(o)));

  // Base weights: time decay by listed age; undated rows take the dated median weight.
  let w0: number[] = train.map(() => 1);
  if (cfg.decay_half_life_days !== null) {
    const half = cfg.decay_half_life_days;
    const raw = train.map((o) => Math.pow(0.5, (Math.exp(o.ln_age) - 1) / half));
    const dated = train.map((o, i) => (o.age_imputed ? -1 : i)).filter((i) => i >= 0).map((i) => raw[i]!);
    const medW = dated.length ? median(dated) : 1;
    w0 = raw.map((w, i) => (train[i]!.age_imputed ? medW : w));
  }

  const rows = train.map(design);
  const ys = train.map(yOf);
  // Per-column ridge penalties: intercept unpenalised; category dummies take fe_lambda
  // (partial pooling toward the baseline) when it is set.
  const p = rows[0]!.length;
  const lambdas = new Array<number>(p).fill(cfg.lambda);
  lambdas[0] = 0;
  if (cfg.fe_lambda !== null) {
    let cursor = 1 + (terms.has('ln_tvl') ? 1 : 0) + (terms.has('ln_age') ? 1 : 0) + (terms.has('growth_7d') ? 1 : 0) + (cfg.hinge_tvl ? 1 : 0);
    for (let j = cursor; j < p; j++) lambdas[j] = cfg.fe_lambda;
  }
  let beta = ridgeSolve(rows, ys, w0, lambdas);
  if (cfg.huber) {
    for (let it = 0; it < HUBER_ITERS; it++) {
      const res = ys.map((y, i) => y - predict(beta, rows[i]!));
      const abs = res.map(Math.abs).sort((a, b) => a - b);
      let scale = abs[Math.floor(abs.length / 2)]! / 0.6745;
      if (!(scale > 1e-9)) scale = Math.sqrt(res.reduce((s, r) => s + r * r, 0) / Math.max(res.length, 1)) || 1;
      const c = HUBER_C * scale;
      const wh = w0.map((w, i) => {
        const a = Math.abs(res[i]!);
        return w * (a <= c ? 1 : c / Math.max(a, 1e-12));
      });
      const next = ridgeSolve(rows, ys, wh, lambdas);
      let moved = 0;
      for (let j = 0; j < next.length; j++) moved = Math.max(moved, Math.abs(next[j]! - beta[j]!));
      beta = next;
      if (moved < 1e-10) break;
    }
  }
  return {
    beta,
    design,
    predict: (o) => predict(beta, design(o)) + shift(o),
  };
}

interface TestReport {
  name: string;
  n_train: number;
  n_test: number;
  rmse_log: number;
  r2_log: number;
  spearman_log: number;
  interval_hit_pct: number;
  median_ape_pct: number;
  median_multiple: number;
}

/* ==/MODEL CARD== */

function scoreOnTest(fit: Fitted, test: Obs[]): number | null {
  if (test.length === 0) return null;
  let ss = 0;
  for (const o of test) {
    const e = o.y - fit.predict(o);
    ss += e * e;
  }
  return Math.sqrt(ss / test.length);
}

/** Rank Spearman of the fit on a held-out test — the board is a ranking, so rank correlation is
 * the honest headline: it ignores the scale of the errors and asks whether the order is right. */
function spearman(pairs: Array<{ x: number; y: number }>): number {
  const n = pairs.length;
  if (n < 2) return 0;
  const rank = (key: (p: { x: number; y: number }) => number) => {
    const order = pairs.map((p, i) => ({ i, v: key(p) })).sort((a, b) => a.v - b.v || a.i - b.i);
    const r = new Array<number>(n);
    let i = 0;
    while (i < order.length) {
      let j = i;
      while (j + 1 < order.length && order[j + 1]!.v === order[i]!.v) j++; // ties share the mean rank
      const mean = (i + j) / 2 + 1;
      for (let k = i; k <= j; k++) r[order[k]!.i] = mean;
      i = j + 1;
    }
    return r;
  };
  const rx = rank((p) => p.x);
  const ry = rank((p) => p.y);
  const mx = rx.reduce((s, v) => s + v, 0) / n;
  const my = ry.reduce((s, v) => s + v, 0) / n;
  let num = 0;
  let dx = 0;
  let dy = 0;
  for (let i = 0; i < n; i++) {
    const a = rx[i]! - mx;
    const b = ry[i]! - my;
    num += a * b;
    dx += a * a;
    dy += b * b;
  }
  return Math.round((num / Math.sqrt(Math.max(dx * dy, 1e-12))) * 1000) / 1000;
}

function fullReport(fit: Fitted, test: Obs[], name: string, nTrain: number): TestReport {
  let ssRes = 0;
  let ssTot = 0;
  const apes: number[] = [];
  const ybar = test.reduce((s, o) => s + o.y, 0) / test.length;
  const pairs: Array<{ x: number; y: number }> = [];
  for (const o of test) {
    const yhat = fit.predict(o);
    ssRes += (o.y - yhat) ** 2;
    ssTot += (o.y - ybar) ** 2;
    apes.push(Math.abs(Math.exp(yhat) - o.mcap) / o.mcap);
    pairs.push({ x: yhat, y: o.y });
  }
  return {
    name,
    n_train: nTrain,
    n_test: test.length,
    rmse_log: Math.round(Math.sqrt(ssRes / Math.max(test.length, 1)) * 1000) / 1000,
    r2_log: Math.round((ssTot > 0 ? 1 - ssRes / ssTot : 0) * 1000) / 1000,
    spearman_log: spearman(pairs),
    interval_hit_pct: 0,
    median_ape_pct: Math.round(median(apes) * 1000) / 10,
    median_multiple: 1,
  };
}

/* =MODEL CARD: buildTests - the two 80/20 splits and the walk-forward fold= */
/** The three held-out tests, as (train, test) pairs over the tokened lane. */
export function buildTests(obs: Obs[]): Array<{ name: string; train: Obs[]; test: Obs[] }> {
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
 * Forward stepwise selection, every decision made on the three held-out tests only,
 * under the chosen estimator config. A term passes when it lowers mean held-out
 * log-RMSE by more than TERM_PASS_MARGIN and wins at least TERM_PASS_WINS of the
 * three tests. In-sample fit never votes.
 */
/* ==/MODEL CARD== */

export function selectTerms(obs: Obs[], feKeep: Set<string>, cfg: FitConfig): { kept: Term[]; verdicts: TermVerdict[]; tests: Array<{ name: string; train: Obs[]; test: Obs[] }> } {
  const tests = buildTests(obs);
  const kept: Term[] = [];
  const verdicts: TermVerdict[] = [];
  for (const term of CANDIDATE_TERMS) {
    const base = new Set(kept);
    const withTerm = new Set<Term>([...kept, term]);
    const deltas: TermVerdict['deltas'] = [];
    for (const t of tests) {
      const rmseBase = scoreOnTest(fitModel(cfg, t.train, base, feKeep), t.test);
      const rmseWith = scoreOnTest(fitModel(cfg, t.train, withTerm, feKeep), t.test);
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
// v3 variant lab: every estimator variant measured on the same three held-out
// tests plus a leave-one-out diagnostic. The honest numbers ship in the
// README, the method view and the model card — adopted or rejected.
// ---------------------------------------------------------------------------

export interface VariantResult {
  name: string;
  config: FitConfig;
  /** Per-test held-out log RMSE (same order as buildTests). */
  rmses: number[];
  /** Per-test held-out log R². */
  r2s: number[];
  mean_rmse: number;
  walk_rmse: number;
  walk_r2: number;
  /** Leave-one-out refit RMSE over the whole tokened lane. */
  loo_rmse: number;
  verdict: string;
}

function r3(n: number): number {
  return Math.round(n * 1000) / 1000;
}

/** Leave-one-out refit RMSE: drop one peer, refit, predict it; over the whole lane. */
function looRmse(cfg: FitConfig, obs: Obs[], terms: Set<Term>, feKeep: Set<string>): number {
  let ss = 0;
  for (let i = 0; i < obs.length; i++) {
    const train = obs.filter((_, j) => j !== i);
    const fit = fitModel(cfg, train, terms, feKeep);
    const e = obs[i]!.y - fit.predict(obs[i]!);
    ss += e * e;
  }
  return Math.sqrt(ss / Math.max(obs.length, 1));
}

function evalVariant(name: string, cfg: FitConfig, obs: Obs[], tests: Array<{ name: string; train: Obs[]; test: Obs[] }>, terms: Set<Term>, feKeep: Set<string>): VariantResult {
  const rmses: number[] = [];
  const r2s: number[] = [];
  let walkRmse = 0;
  let walkR2 = 0;
  for (const t of tests) {
    const rep = fullReport(fitModel(cfg, t.train, terms, feKeep), t.test, t.name, t.train.length);
    rmses.push(rep.rmse_log);
    r2s.push(rep.r2_log);
    if (t.name.startsWith('walk-forward')) {
      walkRmse = rep.rmse_log;
      walkR2 = rep.r2_log;
    }
  }
  return {
    name,
    config: cfg,
    rmses,
    r2s,
    mean_rmse: r3(rmses.reduce((s, r) => s + r, 0) / Math.max(rmses.length, 1)),
    walk_rmse: walkRmse,
    walk_r2: walkR2,
    loo_rmse: r3(looRmse(cfg, obs, terms, feKeep)),
    verdict: '',
  };
}

/**
 * Run every candidate estimator variant against the fixed term set, plus the
 * greedy combinations the adoption rule would actually walk through.
 */
export function runVariantLab(obs: Obs[], feKeep: Set<string>, terms: Set<Term>): VariantResult[] {
  const tests = buildTests(obs);
  const singles = CONFIG_CANDIDATES.map((c) => evalVariant(c.name, { ...BASE_CONFIG, ...c.patch }, obs, tests, terms, feKeep));
  // Greedy path: exactly what chooseConfig evaluates, so the table shows the real decision trail.
  const chosen: Partial<FitConfig> = {};
  const greedy: VariantResult[] = [];
  let cur = evalVariant('v2 base (ridge λ=2 OLS)', BASE_CONFIG, obs, tests, terms, feKeep);
  cur.verdict = 'baseline';
  greedy.push(cur);
  for (const c of CONFIG_CANDIDATES) {
    const cfg = { ...BASE_CONFIG, ...chosen, ...c.patch };
    const v = evalVariant(`+ ${c.name}`, cfg, obs, tests, terms, feKeep);
    const improve = cur.mean_rmse - v.mean_rmse;
    const wins = v.rmses.filter((r, i) => r < cur.rmses[i]!).length;
    if (improve > CONFIG_PASS_MARGIN && wins >= TERM_PASS_WINS) {
      Object.assign(chosen, c.patch);
      v.verdict = `ADOPT — mean held-out RMSE ${improve.toFixed(3)} better, wins ${wins}/3`;
      cur = v;
    } else {
      v.verdict = `reject — mean gain ${improve.toFixed(3)} (needs > ${CONFIG_PASS_MARGIN}), wins ${wins}/3 (needs ≥ ${TERM_PASS_WINS})`;
    }
    greedy.push(v);
  }
  return [...singles, ...greedy];
}

/** Deterministic greedy adoption: an estimator stays only if it clears the margin on the held-out tests. */
export const CONFIG_PASS_MARGIN = 0.005;

export function chooseConfig(obs: Obs[], feKeep: Set<string>, terms: Set<Term>): { config: FitConfig; adopted: string[]; lab: VariantResult[] } {
  const tests = buildTests(obs);
  let cur = evalVariant('base', BASE_CONFIG, obs, tests, terms, feKeep);
  const config: FitConfig = { ...BASE_CONFIG };
  const adopted: string[] = [];
  const lab: VariantResult[] = [cur];
  for (const c of CONFIG_CANDIDATES) {
    const cfg: FitConfig = { ...config, ...c.patch };
    const v = evalVariant(c.name, cfg, obs, tests, terms, feKeep);
    const improve = cur.mean_rmse - v.mean_rmse;
    const wins = v.rmses.filter((r, i) => r < cur.rmses[i]!).length;
    if (improve > CONFIG_PASS_MARGIN && wins >= TERM_PASS_WINS) {
      Object.assign(config, c.patch);
      adopted.push(c.name);
      v.verdict = `ADOPT — mean held-out RMSE −${improve.toFixed(3)}, wins ${wins}/3`;
      cur = v;
    } else {
      v.verdict = `reject — mean gain ${improve.toFixed(3)} ≤ ${CONFIG_PASS_MARGIN} or wins ${wins}/3 < ${TERM_PASS_WINS}`;
    }
    lab.push(v);
  }
  lab[0]!.verdict = adopted.length ? 'baseline (all estimators at v2 defaults)' : 'kept — nothing beat plain ridge OLS';
  return { config, adopted, lab };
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

/* =MODEL CARD: the launch-odds engine - category survival curves with its own leave-one-out Brier calibration= */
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
  const ahead = (ages: number[], age: number): number => ages.filter((a) => a > age).length / Math.max(ages.length, 1);
  const oddsFor = (feCat: string, age: number): LaunchOdds => {
    const cat = byCat.get(feCat) ?? [];
    const pooled = cat.length < POOL_MIN;
    const w = cat.length / (cat.length + POOL_MIN);
    const raw = w * ahead(cat, age) + (1 - w) * ahead(tokenedAges, age);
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
  // ---- leave-one-out calibration on the launches that did happen -------------
  // Each tokened protocol is hidden from its own cohort; the engine predicts at its age
  // from the remaining peers, and the launch it did make is the truth, so the miss is
  // (1 − p)². The baseline is the same question asked of the global ages alone — the
  // bar a category-blind guess sets. Skill > 0 means the category curve carries information.
  const looCalibration = (() => {
    const t0 = all.filter((o) => o.tokened && o.age !== null);
    let bm = 0;
    let bb = 0;
    for (const o of t0) {
      const cat = (byCat.get(o.feCat) ?? []).filter((a) => a !== o.age);
      const glob = tokenedAges.filter((a) => a !== o.age);
      const w = cat.length / (cat.length + POOL_MIN);
      const p = w * ahead(cat, o.age!) + (1 - w) * ahead(glob, o.age!);
      const base = ahead(glob, o.age!);
      bm += (1 - p) ** 2;
      bb += (1 - base) ** 2;
    }
    const n = Math.max(t0.length, 1);
    const brier = bm / n;
    const baseline = bb / n;
    return { brier: Math.round(brier * 10000) / 10000, baseline: Math.round(baseline * 10000) / 10000, skill: Math.round((1 - brier / Math.max(baseline, 1e-9)) * 1000) / 1000, n: t0.length };
  })();
  return { oddsFor, tokenedAges, globalTable, calibration: looCalibration };
}
/* ==/MODEL CARD== */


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
  /** the board's ranked value: expected value = fitted counterfactual × launch odds. */
  implied_value_usd: number;
  /** the conditional fit — what the row is worth if its token launches (odds are 1 for tokened rows). */
  if_launches_usd: number;
  /** the launch probability the rank weights by, from the peers' record (tokened = 1). */
  launch_p: number;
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
  /** Leave-one-out Brier calibration of the launch odds, scored on the launches that did happen. */
  calibration: { brier: number; baseline: number; skill: number; n: number };
  coefficients: { intercept: number; terms: Record<string, number>; categories: Record<string, number> };
  fe_categories: string[];
  imputed_age_days: number;
  lambda: number;
  /** The estimator chosen by the deterministic greedy walk over the variant lab. */
  estimator: { adopted: string[]; label: string };
  /** The full variant lab — adopted and rejected rows alike, with held-out numbers. */
  variant_lab: Array<{ name: string; rmses: number[]; r2s: number[]; mean_rmse: number; walk_rmse: number; walk_r2: number; loo_rmse: number; verdict: string }>;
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

/** Design observations over the tokened lane, with the shared imputed age. */
export function buildObs(tokened: SnapshotProtocol[], asOf: string): { obs: Obs[]; imputedAge: number; toObs: (p: SnapshotProtocol) => Obs } {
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
  return { obs: tokened.map(toObs), imputedAge, toObs };
}

/** Category effects basis: raw categories with >= FE_MIN_PEERS tokened peers; the rest pool into baseline. */
export function feCategories(obs: Obs[]): { feKeep: Set<string>; counts: Map<string, number> } {
  const counts = new Map<string, number>();
  for (const o of obs) if (o.category !== null) counts.set(o.category, (counts.get(o.category) ?? 0) + 1);
  const feKeep = new Set([...counts.entries()].filter(([, n]) => n >= FE_MIN_PEERS).map(([c]) => c).sort());
  return { feKeep, counts };
}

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
  const { obs, imputedAge, toObs } = buildObs(tokened, asOf);

  // Category effects basis: raw categories with >= FE_MIN_PEERS tokened peers; the rest pool into baseline.
  const catCounts = new Map<string, number>();
  for (const o of obs) if (o.category !== null) catCounts.set(o.category, (catCounts.get(o.category) ?? 0) + 1);
  const feKeep = new Set([...catCounts.entries()].filter(([, n]) => n >= FE_MIN_PEERS).map(([c]) => c).sort());

  // ---- v3 estimator choice: deterministic greedy walk over the variant lab -
  // Estimator variants are compared on the fixed v2 term set (apples to apples),
  // then terms are re-selected under the chosen estimator. The full lab ships
  // in the model card — adopted and rejected rows alike.
  const labBaseTerms = new Set<Term>(['ln_tvl', 'growth_7d', 'category_fe']);
  const { config: chosen, adopted, lab } = chooseConfig(obs, feKeep, labBaseTerms);

  // ---- term selection on the three held-out tests (under chosen estimator) -
  const { kept, verdicts, tests } = selectTerms(obs, feKeep, chosen);

  // ---- final fit + honest fit statistics ---------------------------------
  const terms = new Set(kept);
  const finalFit = fitModel(chosen, obs, terms, feKeep);
  const beta = finalFit.beta;
  let ssRes = 0;
  let ssTot = 0;
  const ybar = obs.reduce((s, o) => s + o.y, 0) / obs.length;
  for (const o of obs) {
    const yhat = finalFit.predict(o);
    ssRes += (o.y - yhat) ** 2;
    ssTot += (o.y - ybar) ** 2;
  }
  const inSample = { r2_log: Math.round((ssTot > 0 ? 1 - ssRes / ssTot : 0) * 1000) / 1000, rmse_log: Math.round(Math.sqrt(ssRes / obs.length) * 1000) / 1000 };

  const validations = tests.map((t) => fullReport(fitModel(chosen, t.train, terms, feKeep), t.test, t.name, t.train.length));

  // ---- prediction intervals from pooled held-out residuals ----------------
  // Per fold, the band comes from the TRAIN residuals only and is scored on the
  // TEST rows: an honest, walk-forward answer to "is the printed range honest?"
  const residuals: number[] = [];
  tests.forEach((t, i) => {
    const b = fitModel(chosen, t.train, terms, feKeep);
    const tr: number[] = [];
    const mults: number[] = [];
    for (const o of t.train) tr.push(o.y - b.predict(o));
    const tq10 = quantile(tr, 0.1);
    const tq90 = quantile(tr, 0.9);
    let hit = 0;
    for (const o of t.test) {
      const yhat = b.predict(o);
      residuals.push(o.y - yhat);
      mults.push(Math.exp(yhat) / Math.max(o.mcap, 1));
      if (yhat + tq10 <= o.y && o.y <= yhat + tq90) hit++;
    }
    validations[i]!.interval_hit_pct = Math.round((hit / Math.max(t.test.length, 1)) * 1000) / 10;
    validations[i]!.median_multiple = Math.round(quantile(mults, 0.5) * 100) / 100;
  });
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
    formula: `log(mcap) = intercept${terms.has('ln_tvl') ? ' + b1·log(TVL)' : ''}${terms.has('ln_age') ? ' + b2·log(1+age)' : ''}${terms.has('growth_7d') ? ' + b3·growth_7d' : ''}${terms.has('category_fe') ? ' + category effects' : ''} — chosen by a 13-variant held-out lab (greedy, deterministic; ${adopted.length ? 'adopted: ' + adopted.join(', ') : 'kept the base estimator'}), fitted on the ${obs.length} tokened protocols only; every term earned its seat on 3 held-out tests. The board ranks by expected value = the fitted counterfactual (what a token on this record would be worth) × the launch odds (how often a protocol this age, in this category, still has its launch ahead of it, from the peers' record); tokened rows have launched, so their odds are 1 and they price the market's own answer.`,
    n_peers: obs.length,
    kept_terms: kept,
    verdicts,
    validations,
    in_sample: inSample,
    interval: { q10: round4(q10), q90: round4(q90), sigma: round4(sigma), level: '80% interval: pooled held-out residual deciles (3 tests)' },
    coefficients: { intercept: round4(beta[0]!), terms: coefTerms, categories: coefCats },
    fe_categories: [...feKeep].sort(),
    imputed_age_days: imputedAge,
    lambda: chosen.lambda,
    estimator: {
      adopted,
      label: adopted.length ? `base + ${adopted.join(' + ')}` : 'base ridge OLS (λ=2)',
    },
    variant_lab: lab.map((v) => ({ name: v.name, rmses: v.rmses, r2s: v.r2s, mean_rmse: v.mean_rmse, walk_rmse: v.walk_rmse, walk_r2: v.walk_r2, loo_rmse: v.loo_rmse, verdict: v.verdict })),
  };

  // ---- launch odds engine --------------------------------------------------
  const oddsInput = snapshot.protocols.map((p) => ({
    age: ageDays(asOf, p.listed_at),
    tokened: isTokened(p),
    feCat: feCategoryOf(p, feKeep),
  }));
  const oddsEngine = buildOddsEngine(oddsInput);
  modelCard.calibration = oddsEngine.calibration;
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
    if (r.lane === 'excluded') return `${r.reason ?? 'excluded from the farmable board'}; kept on the page as the ledger, ranked after the farmable lanes`;
    const bits: string[] = [];
    if (r.lane === 'pre') {
      if (r.flags.includes('custodial')) bits.push('its TVL is custodial, so it cannot be farmed by deposit');
      if (r.odds?.pooled) bits.push(`its category is thin (${r.odds.cohort_n} tokened peers), so the odds blend in global data`);
      if (r.age === null) bits.push(`DefiLlama records no listing date, so age is imputed at ${imputedAge}d`);
      if (r.age !== null && r.age < 90) bits.push(`only ${r.age}d old — the ${r.odds?.odds_pct ?? 100}% odds are near-certain by construction, not a launch promise`);
      bits.push(`the rank weights this fit by the ${r.odds ? r.odds.odds_pct.toFixed(0) : 10}% launch odds — expected value, never a promise a token comes`);
    } else {
      const disc = r.p.mcap_usd ? Math.round((implied / r.p.mcap_usd - 1) * 1000) / 10 : 0;
      bits.push(disc < 0
        ? `the market pays ${Math.abs(disc)}% less than the model's fit — value or risk the regression does not see`
        : `the market pays ${disc}% more than the fit — priced for growth the snapshot cannot measure`);
      bits.push('a token already trades here, so the row is market reference — the pre-token lanes lead the board');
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
    // launch odds for every row that still may launch (tokened rows have launched: P = 1)
    const odds = lane !== 'tokened' ? oddsEngine.oddsFor(feCategoryOf(p, feKeep), age ?? imputedAge) : null;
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

  // ---- farmable-first ranking ------------------------------------------------
  // The board ranks by expected value: the fitted counterfactual (what a token on this
  // record would be worth) × the launch odds (the peers' record — how often a protocol this
  // age, in this category, still has its launch ahead of it). A tokened row has launched,
  // so its odds are 1 and its row prices the market's own answer; the expected value is the
  // probability-weighted worth of farming the row, not a promise that a token comes.
  for (const r of pending) {
    const rawFit = clampValue(Math.exp(r.bd.fitted_log));
    const age = r.age ?? imputedAge;
    const tier = tierFor(r);
    const verdict = farmVerdictFor(r.p, age, rawFit, r.odds?.odds_pct ?? null, {
      isExcluded: r.lane === 'excluded',
      custodial: r.flags.includes('custodial'),
      tier,
    });
    const steps = farmStepsFor(r.p, age, rawFit, verdict, r.odds?.odds_pct ?? null, r.lane === 'excluded');
    const caveat = caveatFor(r, rawFit);
    const p = r.lane === 'tokened' ? 1 : r.odds ? r.odds.odds_pct / 100 : 0.1;
    const implied = clampValue(Math.round(rawFit * p));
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
      if_launches_usd: rawFit,
      launch_p: Math.round(p * 1000) / 1000,
      lo_usd: r.bd.lo_usd,
      hi_usd: r.bd.hi_usd,
      discount_pct: r.isTok ? Math.round((rawFit / r.p.mcap_usd! - 1) * 1000) / 10 : null,
      multiple: Math.round((rawFit / Math.max(r.p.tvl_usd, 1)) * 1000) / 1000,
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

  // ---- strict global ranking: expected value desc, slug breaks ties ----------
  // The board the gate sees is exactly the farmable set: pre-token protocols the reader can
  // actually act on — no CEX, no bridges or liquid staking (their "launch" is a wrapped
  // asset, never an airdrop), no wrapped/versioned products — ranked by expected value.
  // Tokened rows (market reference) and the rest of the ledger follow with the next ranks
  // in the same value order, so page and board.json always agree.
  const UNFARMABLE_CATS = new Set(['Bridge', 'Canonical Bridge', 'Liquid Staking', 'Liquid Restaking', 'Restaked BTC', 'CEX']);
  const onBoard = (r: BoardRow) =>
    r.lane === 'pre' && !r.flags.includes('custodial') && !r.flags.includes('wrapper') && !UNFARMABLE_CATS.has(r.category ?? '');
  scored.sort((a, b) => b.implied_value_usd - a.implied_value_usd || (a.slug < b.slug ? -1 : 1));
  let rankCursor = 0;
  for (const r of scored) if (onBoard(r)) r.rank = ++rankCursor;
  for (const r of scored) if (!onBoard(r)) r.rank = ++rankCursor;

  const board = scored.filter(onBoard);
  // the page renders rows in rank order, so the shared array must agree with the ranks:
  scored.sort((a, b) => a.rank - b.rank);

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
  return { board, radar };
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
  const ranked = new Set(board.map((r) => r.slug));
  for (const s of snapshot.watchlist) {
    if (!ranked.has(s)) return `watchlist slug missing from the board: ${s}`;
  }
  const UNFARMABLE = ['Bridge', 'Canonical Bridge', 'Liquid Staking', 'Liquid Restaking', 'Restaked BTC', 'CEX'];
  if (board.some((r) => r.lane !== 'pre' || r.flags.includes('custodial') || r.flags.includes('wrapper') || UNFARMABLE.includes(r.category ?? ''))) {
    return `the board holds a non-farmable row: only farmable pre-token protocols lead`;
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
export function dataScript(radar: RadarData, meta?: { board_sha?: string }): string {
  const head = meta?.board_sha ? `window.RADAR_META=${JSON.stringify({ board_sha: meta.board_sha })};\n` : '';
  return `${head}window.RADAR=${JSON.stringify(radar)};\n`;
}
