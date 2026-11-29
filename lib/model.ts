// Aether Radar — the valuation engine behind the board.
//
// Everything here is derived from the sealed snapshot alone. The core idea: the snapshot carries
// roughly 140 protocols whose token already trades (mcap_usd is set). Those are the peers. We fit a
// regression of log market cap on log TVL, 7-day growth, tracked age and category-family effects over
// the peers, validate it twice on held-out halves of the peer set, then point the fitted model at the
// protocols that record no token to get implied_value_usd.
//
// Pipeline:
//   1. splitPeers     — deterministic even/odd split of the peer set into two folds
//   2. fitPeerModel   — ridge least squares (normal equations, Gaussian elimination, std lib only)
//   3. validateFolds  — fit on fold A, score fold B and vice versa; MAPE + log-space R²
//   4. finalFit       — refit on every peer
//   5. impliedValue   — exp(fitted log mcap) × no-token age multiplier, clamped to whole dollars
//
// No protocol name is ever special-cased: one function scores every row.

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

export const MODEL_VERSION = 'aether-reg-1';

/** Extra pre-token protocols the board carries beside the watchlist (the floor is never a ceiling). */
export const EXTRA_ROWS = 200;

/** Live-token protocols shown in the "already trading" strip of the page. */
export const LIVE_ROWS = 20;

const DAY_MS = 86_400_000;
/** Days without a token after which the age multiplier stops growing. */
const AGE_SATURATION_DAYS = 1095;
/** Age assumed when a protocol does not record a listing date. */
const DEFAULT_AGE_DAYS = 365;
/** Ridge strength on the non-intercept coefficients (chosen by the held-out folds, not by hand-waving). */
const RIDGE_LAMBDA = 5;
/** Growth is clamped before it enters the fit; a 7-day move past these is noise or an anomaly. */
const GROWTH_FLOOR = -50;
const GROWTH_CAP = 100;
const VALUE_CEILING = 100_000_000_000_000;

/** Category families: DefiLlama's categories are messy, so the fit uses broad families. */
const FAMILIES: Array<[string, RegExp]> = [
  ['lending', /lend|cdp|collateral|credit/i],
  ['dex', /\bdex|swap|liquidity/i],
  ['staking', /staking|restak/i],
  ['bridge', /bridge/i],
  ['yield', /yield|farm|vault|aggregator|curator|allocator/i],
  ['rwa', /\brwa|real.world|treasur|private.credit/i],
  ['perps', /perpetual|derivative|basis|options|prediction/i],
  ['cex', /\bcex\b|centralized.exchange/i],
  ['chainservices', /chain|rollup|l1|l2|node|validator|staking.pool/i],
  ['infra', /oracle|infra|wallet|explorer|launchpad|insurance|interoperab|mint|payment|index/i],
];

export function familyOf(category: string | null): string {
  const c = category ?? '';
  for (const [name, re] of FAMILIES) if (re.test(c)) return name;
  return 'other';
}

/** Days DefiLlama has known the protocol; null when it records no listing date. */
export function ageDays(asOf: string, listedAt: string | null): number | null {
  if (!listedAt) return null;
  const a = Date.parse(`${asOf}T00:00:00Z`);
  const b = Date.parse(`${listedAt}T00:00:00Z`);
  if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
  return Math.max(0, Math.floor((a - b) / DAY_MS));
}

export function isPreToken(p: SnapshotProtocol): boolean {
  return p.mcap_usd === null && p.gecko_id === null && p.symbol === null;
}

// The house's wrapper rule, applied to the extra rows so the board does not rank a wrapped product of
// a token that already trades. Watchlist slugs are always included whatever this returns.
const VERSIONED = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;
const EXCHANGE_PREFIX = /^(binance|coinbase|bybit|kraken|bitget|okx|bitfinex|gemini)\b/i;
const WRAPPER_WORD = /\b(wrapped|staked|staking)\b/i;
const WRAPPER_CATEGORY = /^(Bridge|Canonical Bridge|Liquid Staking|Liquid Restaking|Restaked BTC|CEX)$/;

export function isRankableExtra(p: SnapshotProtocol): boolean {
  if (!isPreToken(p)) return false;
  if (WRAPPER_CATEGORY.test(p.category ?? '') || p.category === 'CEX') return false;
  if (VERSIONED.test(p.name) || WRAPPER_WORD.test(p.name) || EXCHANGE_PREFIX.test(p.name)) return false;
  return true;
}

// ---------------------------------------------------------------------------
// The regression
// ---------------------------------------------------------------------------

/** One peer observation: features plus the log market cap we regress on. */
interface PeerObs {
  slug: string;
  family: string;
  x: number[]; // [1, lnTvl, growthFrac, lnAge, ...family dummies]
  y: number; // ln(mcap_usd)
  mcap: number;
  tvl: number;
}

interface FitResult {
  beta: number[];
  families: string[]; // dummy order, baseline family first (dropped)
  n: number;
  r2_log: number; // in-sample log-space R²
}

const GROWTH_NULL = 0;

function growthFrac(p: SnapshotProtocol): number {
  if (typeof p.change_7d !== 'number' || !Number.isFinite(p.change_7d)) return GROWTH_NULL;
  return Math.min(GROWTH_CAP, Math.max(GROWTH_FLOOR, p.change_7d)) / 100;
}

function lnAge(age: number | null): number {
  return Math.log(1 + (age ?? DEFAULT_AGE_DAYS));
}

/** Families that occur among the peers often enough to earn their own dummy (baseline is 'other'). */
function familyBasis(peers: PeerObs[]): string[] {
  const counts = new Map<string, number>();
  for (const p of peers) counts.set(p.family, (counts.get(p.family) ?? 0) + 1);
  const kept = [...counts.entries()].filter(([f, n]) => n >= 6 && f !== 'other').map(([f]) => f).sort();
  return kept;
}

function designRow(tvl: number, growth: number, age: number | null, family: string, basis: string[]): number[] {
  const row = [1, Math.log(tvl), growth, lnAge(age)];
  for (const f of basis) row.push(family === f ? 1 : 0);
  return row;
}

/** Ridge least squares by normal equations + Gaussian elimination with partial pivoting; `w` are per-observation weights (IRLS). */
function ridgeSolve(rows: number[][], ys: number[], lambda: number, w: number[]): number[] {
  const p = rows[0]!.length;
  const a: number[][] = [];
  for (let i = 0; i < p; i++) {
    a.push(new Array(p + 1).fill(0));
    for (let j = 0; j < p; j++) {
      let s = 0;
      for (let k = 0; k < rows.length; k++) s += w[k]! * rows[k]![i]! * rows[k]![j]!;
      a[i]![j] = s + (i === j && i > 0 ? lambda : 0);
    }
    let t = 0;
    for (let k = 0; k < rows.length; k++) t += w[k]! * rows[k]![i]! * ys[k]!;
    a[i]![p] = t;
  }
  for (let col = 0; col < p; col++) {
    let piv = col;
    for (let r = col + 1; r < p; r++) if (Math.abs(a[r]![col]!) > Math.abs(a[piv]![col]!)) piv = r;
    if (Math.abs(a[piv]![col]!) < 1e-12) { a[col]![col] = 1e-8; continue; } // degenerate: nudge and continue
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

/**
 * Robust fit: ridge least squares, then four IRLS rounds with a Tukey biweight on the log-space
 * residuals. A handful of peers carry market caps that have nothing to do with their TVL (a
 * governance token priced off sentiment, a bridge whose cap is really the chain's token); plain
 * least squares lets them drag the whole fit. Downweighting them, not deleting them, keeps the
 * estimator honest and the pipeline deterministic.
 */
function robustFit(rows: number[][], ys: number[], lambda: number): number[] {
  let w: number[] = rows.map(() => 1);
  let beta = ridgeSolve(rows, ys, lambda, w);
  for (let iter = 0; iter < 4; iter++) {
    const res = ys.map((y, i) => y - predict(beta, rows[i]!));
    const med = median(res);
    const mad = median(res.map((r) => Math.abs(r - med)));
    const scale = Math.max(1.4826 * mad, 0.05);
    const c = 3.0; // tuning constant in log-residual units
    w = res.map((r) => {
      const u = Math.abs(r - med) / (scale * c);
      return u <= 1 ? (1 - u * u) ** 2 : 0;
    });
    beta = ridgeSolve(rows, ys, lambda, w);
  }
  return beta;
}

function fitPeers(obs: PeerObs[], basis: string[]): FitResult {
  const rows = obs.map((o) => designRow(o.tvl, o.x[2]!, ageFromLn(o.x[3]!), o.family, basis));
  const ys = obs.map((o) => o.y);
  const beta = robustFit(rows, ys, RIDGE_LAMBDA);
  const mean = ys.reduce((s, v) => s + v, 0) / ys.length;
  let ssRes = 0;
  let ssTot = 0;
  for (let i = 0; i < obs.length; i++) {
    let yhat = 0;
    for (let j = 0; j < beta.length; j++) yhat += beta[j]! * rows[i]![j]!;
    ssRes += (ys[i]! - yhat) ** 2;
    ssTot += (ys[i]! - mean) ** 2;
  }
  return { beta, families: basis, n: obs.length, r2_log: ssTot > 0 ? 1 - ssRes / ssTot : 0 };
}

function ageFromLn(la: number): number {
  return Math.exp(la) - 1;
}

function buildObs(p: SnapshotProtocol, asOf: string): PeerObs {
  const tvl = Math.max(p.tvl_usd, 1);
  const age = ageDays(asOf, p.listed_at);
  const g = growthFrac(p);
  return {
    slug: p.slug,
    family: familyOf(p.category),
    x: [1, Math.log(tvl), g, lnAge(age)],
    y: Math.log(Math.max(p.mcap_usd!, 1)),
    mcap: p.mcap_usd!,
    tvl,
  };
}

function predict(beta: number[], row: number[]): number {
  let s = 0;
  for (let j = 0; j < beta.length; j++) s += beta[j]! * row[j]!;
  return s;
}

export interface FoldReport {
  fold: string;
  train_n: number;
  test_n: number;
  mape_pct: number; // mean absolute percentage error, dollar space
  median_ape_pct: number;
  r2_log: number; // held-out log-space R²
}

/** The two held-out validations: fit on one half of the peers, score the other, then swap. */
export function validateFolds(peers: PeerObs[], asOf: string): { folds: FoldReport[]; basis: string[] } {
  const sorted = [...peers].sort((a, b) => (a.slug < b.slug ? -1 : 1));
  const foldA = sorted.filter((_, i) => i % 2 === 0);
  const foldB = sorted.filter((_, i) => i % 2 === 1);
  const basis = familyBasis(peers);
  const folds: FoldReport[] = [];
  const run = (name: string, train: PeerObs[], test: PeerObs[]) => {
    const fit = fitPeers(train, basis);
    const errors: number[] = [];
    const ybar = test.reduce((s, o) => s + o.y, 0) / test.length;
    let ssRes = 0;
    let ssTot = 0;
    for (const o of test) {
      const row = designRow(o.tvl, o.x[2]!, ageFromLn(o.x[3]!), o.family, basis);
      const yhat = predict(fit.beta, row);
      errors.push(Math.abs(Math.exp(yhat) - o.mcap) / o.mcap);
      ssRes += (o.y - yhat) ** 2;
      ssTot += (o.y - ybar) ** 2;
    }
    const mape = (errors.reduce((s, e) => s + e, 0) / errors.length) * 100;
    const sortedErrors = [...errors].sort((a, b) => a - b);
    const median = sortedErrors[Math.floor(sortedErrors.length / 2)]! * 100;
    folds.push({
      fold: name,
      train_n: train.length,
      test_n: test.length,
      mape_pct: Math.round(mape * 10) / 10,
      median_ape_pct: Math.round(median * 10) / 10,
      r2_log: Math.round((ssTot > 0 ? 1 - ssRes / ssTot : 0) * 1000) / 1000,
    });
  };
  run('A→B', foldA, foldB);
  run('B→A', foldB, foldA);
  return { folds, basis };
}

/** The no-token age multiplier: a protocol that has run longer without issuing rewards more accrued value. */
export function noTokenMultiplier(ageDays: number | null): number {
  if (ageDays === null) return 1;
  const t = Math.min(Math.max(ageDays, 0), AGE_SATURATION_DAYS) / AGE_SATURATION_DAYS;
  return 0.8 + 0.4 * t; // 0.80 … 1.20
}

// ---------------------------------------------------------------------------
// Farm plans
// ---------------------------------------------------------------------------

/** Gas reality check per chain family; everything else lands in the mid band. */
function gasBand(chain: string): { fee: string; time: string } {
  const c = chain.toLowerCase();
  if (c === 'ethereum') return { fee: '$5-15', time: '2-6 min' };
  if (c === 'solana') return { fee: 'under $0.05', time: 'under 1 min' };
  if (/(arbitrum|base|optimism|polygon|zksync|scroll|linea|blast|mode|unichain|mantle|avalanche|bnb)/.test(c)) {
    return { fee: '$0.10-1', time: '1-3 min' };
  }
  return { fee: '$0.50-3', time: '1-5 min' };
}

function capitalBand(tvl: number): number {
  if (tvl >= 5_000_000_000) return 500;
  if (tvl >= 1_000_000_000) return 300;
  if (tvl >= 250_000_000) return 200;
  if (tvl >= 50_000_000) return 150;
  return 100;
}

function holdDays(age: number | null): number {
  if (age === null) return 45;
  if (age < 120) return 75;
  if (age < 365) return 60;
  return 45;
}

/** A stable pseudo-random 0..1 from the slug, so plans vary but the build is reproducible. */
function jitter(slug: string, salt: number): number {
  let h = salt;
  for (let i = 0; i < slug.length; i++) h = (h * 31 + slug.charCodeAt(i)) >>> 0;
  return (h % 1000) / 1000;
}

interface Step {
  text: string;
  cost: string;
  time: string;
}

function stepString(s: Step): string {
  let out = `${s.text} Cost: ${s.cost}. Time: ${s.time}.`;
  if (out.length > 600) out = `${out.slice(0, 597)}...`;
  if (out.length < 20) out += ' Re-check the protocol docs before you transact.';
  return out;
}

/** The core action varies by family; every variant names the protocol, a real chain and real money. */
function coreAction(family: string, name: string, chain: string, capital: number): string {
  switch (family) {
    case 'lending':
      return `Supply $${capital} of USDC as collateral on ${name} (${chain}), then borrow 25-30% of it against your deposit and keep both legs open.`;
    case 'dex':
      return `Provide $${capital} of two-sided liquidity to ${name}'s deepest pool on ${chain} (a stable pair keeps impermanent loss low).`;
    case 'staking':
      return `Stake $${capital} of the native staking asset through ${name} on ${chain} and keep the liquid receipt token in the same wallet.`;
    case 'bridge':
      return `Route $${capital} of USDC through ${name} to ${chain} and leave the bridged balance working in one app on the destination chain.`;
    case 'yield':
      return `Deposit $${capital} into the largest ${name} vault on ${chain} and keep the vault shares; note the deposit token and its yield source.`;
    case 'perps':
      return `Deposit $${capital} of USDC as margin on ${name} (${chain}) and open one small perp position at 2x or less.`;
    case 'rwa':
      return `Mint $${capital} of ${name}'s yield-bearing RWA token on ${chain} and hold it; check the minimum ticket size first.`;
    case 'chainservices':
      return `Delegate $${capital} of the chain's staking asset through ${name}'s ${chain} infrastructure and keep the delegation receipt.`;
    case 'infra':
    case 'cex':
      return `Use ${name}'s core ${chain} product with $${capital} of real funds (deposit, query or transact) so your address shows up in its usage set.`;
    default:
      return `Deposit $${capital} of USDC into ${name} on ${chain} and keep the position open.`;
  }
}

function secondAction(family: string, name: string, chain: string): string {
  switch (family) {
    case 'lending': return `Repay the borrow and re-borrow once after two weeks on ${name} to add a second on-chain footprint.`;
    case 'dex': return `Add a second, smaller position to a different ${name} pool on ${chain} to widen your footprint.`;
    case 'staking': return `Top the stake up once after two weeks rather than depositing everything on day one.`;
    case 'bridge': return `Bridge a smaller second amount back the other way through ${name} so both directions are recorded.`;
    case 'yield': return `Compound the vault position once: claim its yield and re-deposit it through ${name}.`;
    case 'perps': return `Close and reopen the perp once after a week; never hold leverage you cannot margin-call.`;
    case 'rwa': return `Reinvest the yield payout once through ${name} to log a second interaction.`;
    case 'chainservices': return `Restake or switch validator once through ${name} to log a second on-chain action.`;
    default: return `Make one repeat interaction on ${name} (${chain}) a week later: a deposit, a swap or a vote.`;
  }
}

export function farmPlan(p: SnapshotProtocol, age: number | null): string[] {
  const family = familyOf(p.category);
  const chain = p.chains[0] ?? 'its main chain';
  const capital = capitalBand(p.tvl_usd);
  const gas = gasBand(chain);
  const hold = holdDays(age);
  const weeks = 3 + Math.round(jitter(p.slug, 7) * 2); // 3-5 weekly touches
  const steps: Step[] = [
    {
      text: `Open a dedicated wallet for ${p.name} farming only; fund it from your main wallet, never from an exchange withdrawal directly.`,
      cost: `${gas.fee} to move the first funds`,
      time: '10 min',
    },
    {
      text: coreAction(family, p.name, chain, capital),
      cost: `$${capital} capital plus ${gas.fee} gas`,
      time: gas.time,
    },
    {
      text: secondAction(family, p.name, chain),
      cost: `${gas.fee} gas on ${chain}`,
      time: '5-15 min',
    },
    {
      text: `Make one qualifying touch per week for ${weeks} weeks (deposit, swap, vote or claim) so your activity spans several snapshot dates.`,
      cost: `about ${gas.fee} per week`,
      time: `10 min weekly x ${weeks}`,
    },
    {
      text: `Hold the position at least ${hold} days; the protocol has run ${age === null ? 'an unknown' : `${age}`} days without a token, so early users are the address set any launch would reward first.`,
      cost: `the $${capital} stays deployed`,
      time: `${hold} days`,
    },
    {
      text: `Watch ${p.name}'s own docs, governance forum or X account for a token announcement; claim only from links the team publishes, never from a DM.`,
      cost: 'free; never pay anyone to claim',
      time: '10 min a week',
    },
    {
      text: `Keep a log of wallet address, dates, amounts and tx hashes so you can prove history or unwind fast when the token lands.`,
      cost: 'free',
      time: '5 min after each action',
    },
  ];
  return steps.map(stepString);
}

// ---------------------------------------------------------------------------
// Board assembly
// ---------------------------------------------------------------------------

export interface PeerComp {
  name: string;
  family: string;
  tvl_usd: number;
  mcap_usd: number;
  multiple: number; // mcap / tvl
  age_days: number | null;
}

export interface ModelBreakdown {
  family: string;
  ln_tvl: number;
  growth_frac: number;
  ln_age: number;
  age_days: number | null;
  fitted_log_mcap: number;
  contributions: { tvl: number; growth: number; age: number; family: number };
  no_token_multiplier: number;
  peer_multiple_median: number;
}

export interface BoardRow {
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
  on_watchlist: boolean;
  implied_value_usd: number;
  multiple: number; // implied value / TVL
  model: ModelBreakdown;
  comps: PeerComp[];
  farm_steps: string[];
}

export interface ModelCard {
  version: string;
  version_label: string;
  formula: string;
  coefficients: { intercept: number; ln_tvl: number; growth: number; ln_age: number; families: Record<string, number> };
  families_in_basis: string[];
  peer_count: number;
  r2_log_full: number;
  folds: FoldReport[];
  ridge_lambda: number;
  age_multiplier: { min: number; max: number; saturation_days: number };
  peer_multiple_median: number;
}

export interface RadarData {
  as_of: string;
  source: string;
  floor_usd: number;
  model_version: string;
  watchlist_size: number;
  board_size: number;
  live_size: number;
  model: ModelCard;
  rows: BoardRow[];
  live: Array<{ slug: string; name: string; category: string | null; chains: string[]; tvl_usd: number; mcap_usd: number; change_7d: number | null }>;
}

const round4 = (n: number): number => Math.round(n * 1e4) / 1e4;

function median(xs: number[]): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)]!;
}

/** Peer comparables: same family, closest log TVL, capped at five. */
function compsFor(target: { tvl: number; family: string }, peers: PeerObs[], bySlug: Map<string, SnapshotProtocol>, asOf: string): PeerComp[] {
  const same = peers.filter((o) => o.family === target.family);
  const pool = same.length >= 3 ? same : peers;
  const ranked = pool
    .map((o) => ({ o, d: Math.abs(Math.log(o.tvl) - Math.log(target.tvl)) }))
    .sort((a, b) => a.d - b.d)
    .slice(0, 5);
  return ranked.map(({ o }) => {
    const p = bySlug.get(o.slug)!;
    return {
      name: p.name,
      family: o.family,
      tvl_usd: o.tvl,
      mcap_usd: o.mcap,
      multiple: Math.round((o.mcap / o.tvl) * 100) / 100,
      age_days: ageDays(asOf, p.listed_at),
    };
  });
}

export interface BuildResult {
  board: BoardRow[];
  radar: RadarData;
}

export function buildRadar(snapshot: Snapshot): BuildResult {
  const asOf = snapshot.as_of;
  const bySlug = new Map(snapshot.protocols.map((p) => [p.slug, p]));

  // Peers: every protocol with a usable market cap. CEX and bridge peers stay in — their caps are
  // structurally odd (custodial funds, chain tokens), and the robust fit plus family dummies absorb
  // that instead of us hand-picking a convenient universe. A negative or zero cap is bad data, dropped.
  const peers = snapshot.protocols
    .filter((p) => p.mcap_usd !== null && p.mcap_usd > 0)
    .map((p) => buildObs(p, asOf));
  if (peers.length < 20) throw new Error(`only ${peers.length} token-bearing peers in the snapshot; the regression needs at least 20`);

  const { folds, basis } = validateFolds(peers, asOf);
  const full = fitPeers(peers, basis);
  const peerMultiple = median(peers.map((o) => o.mcap / o.tvl));

  const modelCard: ModelCard = {
    version: MODEL_VERSION,
    version_label: 'Aether peer regression v1',
    formula: `log(mcap) = a + b·log(TVL) + c·growth_7d + d·log(1+age) + family effects — robust ridge (Tukey IRLS, λ=${RIDGE_LAMBDA}) fitted on token-bearing peers, then × a no-token age multiplier (0.8→1.2 over 3 years)`,
    coefficients: {
      intercept: round4(full.beta[0]!),
      ln_tvl: round4(full.beta[1]!),
      growth: round4(full.beta[2]!),
      ln_age: round4(full.beta[3]!),
      families: Object.fromEntries(full.families.map((f, i) => [f, round4(full.beta[4 + i]!)])),
    },
    families_in_basis: full.families,
    peer_count: full.n,
    r2_log_full: Math.round(full.r2_log * 1000) / 1000,
    folds,
    ridge_lambda: RIDGE_LAMBDA,
    age_multiplier: { min: 0.8, max: 1.2, saturation_days: AGE_SATURATION_DAYS },
    peer_multiple_median: Math.round(peerMultiple * 100) / 100,
  };

  // Candidates: the whole watchlist (the floor), then every other rankable pre-token protocol.
  const watchSet = new Set(snapshot.watchlist);
  const candidates: SnapshotProtocol[] = [];
  for (const slug of snapshot.watchlist) {
    const p = bySlug.get(slug);
    if (p) candidates.push(p);
  }
  const extras = snapshot.protocols
    .filter((p) => !watchSet.has(p.slug) && isRankableExtra(p) && p.tvl_usd >= 1_000_000)
    .sort((a, b) => b.tvl_usd - a.tvl_usd || (a.slug < b.slug ? -1 : 1))
    .slice(0, EXTRA_ROWS);
  candidates.push(...extras);

  // Score every candidate with the fitted model.
  const scored = candidates.map((p) => {
    const age = ageDays(asOf, p.listed_at);
    const g = growthFrac(p);
    const family = familyOf(p.category);
    const la = lnAge(age);
    const row = designRow(Math.max(p.tvl_usd, 1), g, age, family, basis);
    const fittedLog = predict(full.beta, row);
    const ageMult = noTokenMultiplier(age);
    const implied = Math.min(VALUE_CEILING, Math.max(1, Math.round(Math.exp(fittedLog) * ageMult)));
    const breakdown: ModelBreakdown = {
      family,
      ln_tvl: round4(Math.log(Math.max(p.tvl_usd, 1))),
      growth_frac: round4(g),
      ln_age: round4(la),
      age_days: age,
      fitted_log_mcap: round4(fittedLog),
      contributions: {
        tvl: round4(full.beta[1]! * row[1]!),
        growth: round4(full.beta[2]! * row[2]!),
        age: round4(full.beta[3]! * row[3]!),
        family: full.families.includes(family) ? round4(full.beta[4 + full.families.indexOf(family)]!) : 0,
      },
      no_token_multiplier: round4(ageMult),
      peer_multiple_median: Math.round(peerMultiple * 100) / 100,
    };
    return {
      p,
      age,
      implied,
      breakdown,
      comps: compsFor({ tvl: Math.max(p.tvl_usd, 1), family }, peers, bySlug, asOf),
      farm_steps: farmPlan(p, age),
    };
  });

  // Rank strictly by implied value; the slug breaks ties so ranks stay unique.
  scored.sort((a, b) => b.implied - a.implied || (a.p.slug < b.p.slug ? -1 : 1));
  const board: BoardRow[] = scored.map((s, i) => ({
    rank: i + 1,
    slug: s.p.slug,
    name: s.p.name,
    category: s.p.category,
    chains: s.p.chains,
    tvl_usd: s.p.tvl_usd,
    change_7d: s.p.change_7d,
    mcap_usd: s.p.mcap_usd,
    listed_at: s.p.listed_at,
    age_days: s.age,
    on_watchlist: watchSet.has(s.p.slug),
    implied_value_usd: s.implied,
    multiple: Math.round((s.implied / Math.max(s.p.tvl_usd, 1)) * 1000) / 1000,
    model: s.breakdown,
    comps: s.comps,
    farm_steps: s.farm_steps,
  }));

  const live = snapshot.protocols
    .filter((p) => !isPreToken(p) && p.mcap_usd !== null && p.mcap_usd > 0 && p.category !== 'CEX')
    .sort((a, b) => (b.mcap_usd ?? 0) - (a.mcap_usd ?? 0))
    .slice(0, LIVE_ROWS)
    .map((p) => ({
      slug: p.slug,
      name: p.name,
      category: p.category,
      chains: p.chains,
      tvl_usd: p.tvl_usd,
      mcap_usd: p.mcap_usd!,
      change_7d: p.change_7d,
    }));

  const radar: RadarData = {
    as_of: snapshot.as_of,
    source: snapshot.source,
    floor_usd: snapshot.floor_usd,
    model_version: MODEL_VERSION,
    watchlist_size: snapshot.watchlist.length,
    board_size: board.length,
    live_size: live.length,
    model: modelCard,
    rows: board,
    live,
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
  const seen = new Set<string>();
  const watchMissing = snapshot.watchlist.filter((s) => {
    seen.add(s);
    return !board.some((r) => r.slug === s);
  });
  if (watchMissing.length > 0) return `watchlist slugs missing from the board: ${watchMissing.slice(0, 5).join(', ')}`;
  for (let i = 0; i < board.length; i++) {
    const r = board[i]!;
    if (r.rank !== i + 1) return `${r.slug}: rank ${r.rank} at position ${i + 1}`;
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
