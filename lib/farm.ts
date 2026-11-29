// Aether Radar v2 — farm plans and $/hour verdicts.
//
// Every board row carries 3-12 concrete farm steps (the gate requires it), but the farmable
// subset — the pre-token protocols on the watchlist, the strongest upside candidates, and
// protocols on liquid chains — additionally gets a verdict: explicit per-step costs (gas per
// chain, fees, time), a net-$-per-hour figure and a breakeven line, with the arithmetic shown.
//
// The verdict's shape, for a pre-token protocol:
//   reward_if_launch = implied_FDV × airdrop_share × concentration
//   expected_reward  = reward_if_launch × launch_odds
//   cost_total       = gas(tx × chain band) + swap fees(0.6% of capital) + opportunity(capital × 8%/yr × hold)
//   net_per_hour     = (expected_reward − cost_total) ÷ active_hours
//   breakeven        = the implied FDV at which expected_reward exactly covers cost_total
//
// For already-tokened protocols the same engine prices yield on the live token instead:
//   net_per_hour = (capital × (fee_apr − 4% risk-free) × hold/365 − gas − fees) ÷ active_hours
//
// Deterministic: every number is a formula of snapshot fields; the only per-row variation comes
// from the chain bands and the family bands themselves.

import type { SnapshotProtocol } from './model.ts';

export const LIQUID_CHAINS = ['Ethereum', 'Solana', 'Base', 'Arbitrum', 'BSC', 'Optimism'];

/** Gas per transaction by chain band (rough but explicit; the page shows the arithmetic). */
function gasPerTx(chains: string[]): number {
  const c = chains.map((x) => x.toLowerCase());
  if (c.includes('ethereum')) return 9;
  if (c.includes('solana')) return 0.03;
  if (c.some((x) => /arbitrum|base|optimism|polygon|zksync|scroll|linea|blast|mode|unichain|mantle/.test(x))) return 0.5;
  if (c.some((x) => /avalanche|bnb/.test(x))) return 0.25;
  return 1.2;
}

function capitalBand(tvl: number): number {
  if (tvl >= 5_000_000_000) return 5000;
  if (tvl >= 1_000_000_000) return 3000;
  if (tvl >= 250_000_000) return 1500;
  if (tvl >= 50_000_000) return 750;
  if (tvl >= 10_000_000) return 400;
  return 150;
}

function familyBand(category: string | null): string {
  const c = category ?? '';
  if (/lend|cdp|credit/i.test(c)) return 'lending';
  if (/dex|swap|liquidity/i.test(c)) return 'dex';
  if (/staking|restak/i.test(c)) return 'staking';
  if (/bridge/i.test(c)) return 'bridge';
  if (/yield|farm|vault|curator|allocator|aggregator/i.test(c)) return 'yield';
  if (/rwa|treasur/i.test(c)) return 'rwa';
  if (/perp|derivative|basis|options|prediction/i.test(c)) return 'perps';
  if (/cex/i.test(c)) return 'cex';
  return 'other';
}

function holdDays(age: number): number {
  if (age < 120) return 90;
  if (age < 365) return 75;
  if (age < 730) return 60;
  return 45;
}

/** Airdrop share of supply assumed for an eventual launch (band, stated on the page). */
const AIRDROP_SHARE = 0.05;
const OPP_RATE = 0.08; // forgone stable yield on the deployed capital
const RISK_FREE = 0.04; // the bar a tokened farm must clear

function feeAprBand(family: string): number {
  switch (family) {
    case 'lending': return 0.09;
    case 'dex': return 0.16;
    case 'yield': return 0.11;
    case 'perps': return 0.13;
    case 'staking': return 0.05;
    default: return 0.07;
  }
}

function round2(n: number): number {
  return Math.round(n * 100) / 100;
}

export interface Verdict {
  farmable: boolean;
  tier: 'watchlist' | 'upside' | 'liquid' | 'standard' | 'off';
  capital_usd: number;
  hold_days: number;
  active_hours: number;
  tx_count: number;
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

/**
 * The $/hour verdict. `oddsPct` is the launch-odds figure from the cohort engine (pre-token lane
 * only, null for the tokened and excluded lanes). `isExcluded` rows still get a plan, but the
 * verdict reports them not farmable; so do custodial rows (CEX-style TVL sits on the operator's
 * books — depositing is not farming).
 */
export function farmVerdictFor(p: SnapshotProtocol, age: number, impliedUsd: number, oddsPct: number | null, opts: { isExcluded: boolean; custodial: boolean; tier: Verdict['tier'] }): Verdict {
  const { isExcluded, custodial, tier } = opts;
  const capital = capitalBand(p.tvl_usd);
  const hold = holdDays(age);
  const tx = 6;
  const gas = round2(gasPerTx(p.chains) * tx);
  const fees = round2(capital * 0.006);
  const opportunity = round2(capital * OPP_RATE * hold / 365);
  const hours = round2(1.2 + tx * 0.12 + hold / 30); // setup + weekly touches + claim prep
  const costTotal = round2(gas + fees + opportunity);
  const family = familyBand(p.category);

  if (isExcluded) {
    return {
      farmable: false, tier: 'off', capital_usd: capital, hold_days: hold, active_hours: hours, tx_count: tx,
      gas_usd: gas, fee_usd: fees, opportunity_usd: opportunity, cost_total_usd: costTotal,
      reward_if_launch_usd: null, expected_reward_usd: null, net_usd: null, net_per_hour: null,
      breakeven_implied_usd: null,
      formula: 'not farmable — the protocol sits under the floor; the plan below is a watch-and-verify routine',
    };
  }

  if (custodial && oddsPct !== null) {
    return {
      farmable: false, tier, capital_usd: capital, hold_days: hold, active_hours: hours, tx_count: tx,
      gas_usd: gas, fee_usd: fees, opportunity_usd: opportunity, cost_total_usd: costTotal,
      reward_if_launch_usd: null, expected_reward_usd: null, net_usd: null, net_per_hour: null,
      breakeven_implied_usd: null,
      formula: 'not farmable by deposit — the TVL is custodial (it sits on an exchange\'s books), so on-chain usage a launch would reward cannot be accumulated here; treat the plan below as a watch routine',
    };
  }

  if (oddsPct !== null) {
    // Pre-token: expected airdrop value given the cohort odds.
    const concentration = Math.min(1, (3 * capital) / Math.max(p.tvl_usd, 1));
    const reward = Math.round(impliedUsd * AIRDROP_SHARE * concentration);
    const expected = Math.round(reward * (oddsPct / 100));
    const net = expected - costTotal;
    const perHour = net / hours;
    const shareFactor = Math.round(concentration * 100) / 100;
    const denom = (oddsPct / 100) * AIRDROP_SHARE * concentration;
    const breakeven = denom > 0 ? Math.round(costTotal / denom) : null;
    return {
      farmable: true, tier, capital_usd: capital, hold_days: hold, active_hours: hours, tx_count: tx,
      gas_usd: gas, fee_usd: fees, opportunity_usd: opportunity, cost_total_usd: costTotal,
      reward_if_launch_usd: reward, expected_reward_usd: expected, net_usd: net,
      net_per_hour: Math.round(perHour * 100) / 100,
      breakeven_implied_usd: breakeven,
      formula: `expected = implied $${impliedUsd.toLocaleString('en-US')} × ${AIRDROP_SHARE * 100}% airdrop share × ${shareFactor} concentration × ${oddsPct}% odds = $${expected.toLocaleString('en-US')}; cost = $${gas} gas (${tx} tx) + $${fees} fees (0.6% of $${capital}) + $${opportunity} opportunity ($${capital} × 8%/yr × ${hold}d) = $${costTotal}; net/hr = ($${expected.toLocaleString('en-US')} − $${costTotal}) ÷ ${hours}h`,
    };
  }

  // Tokened: yield on the live token must clear the risk-free bar.
  const apr = feeAprBand(family);
  const netYield = Math.round(capital * Math.max(0, apr - RISK_FREE) * hold / 365);
  const net = netYield - Math.round(gas + fees);
  const perHour = net / hours;
  const breakevenApr = RISK_FREE + ((gas + fees) / capital) * (365 / hold);
  return {
    farmable: true, tier, capital_usd: capital, hold_days: hold, active_hours: hours, tx_count: tx,
    gas_usd: gas, fee_usd: fees, opportunity_usd: opportunity, cost_total_usd: costTotal,
    reward_if_launch_usd: null, expected_reward_usd: netYield, net_usd: net,
    net_per_hour: Math.round(perHour * 100) / 100,
    breakeven_implied_usd: null,
    formula: `net yield = $${capital} × (${(apr * 100).toFixed(0)}% fee APR − 4% risk-free) × ${hold}/365 = $${netYield}; cost = $${gas} gas + $${fees} fees; net/hr = ($${netYield} − $${Math.round(gas + fees)}) ÷ ${hours}h; breakeven APR ${(breakevenApr * 100).toFixed(1)}%`,
  };
}

// ---------------------------------------------------------------------------
// The step plans
// ---------------------------------------------------------------------------

interface Step { text: string; cost: string; time: string }

function stepString(s: Step): string {
  let out = `${s.text} Cost: ${s.cost}. Time: ${s.time}.`;
  if (out.length > 600) out = `${out.slice(0, 597)}...`;
  if (out.trim().length < 20) out += ' Re-check the protocol docs before you transact.';
  return out;
}

function bandName(chains: string[]): string {
  const c = chains.map((x) => x.toLowerCase());
  if (c.includes('ethereum')) return 'Ethereum (high gas: ~$9/tx at typical times)';
  if (c.includes('solana')) return 'Solana (near-zero gas: ~$0.03/tx)';
  if (c.some((x) => /arbitrum|base|optimism|polygon|zksync|scroll|linea|blast|mode|unichain|mantle/.test(x))) return 'an L2 (low gas: ~$0.50/tx)';
  return 'a mid-cost chain (~$1.20/tx)';
}

const CORE: Record<string, (n: string, ch: string, cap: number) => string> = {
  lending: (n, ch, cap) => `Supply $${cap} of USDC as collateral on ${n} (${ch}), borrow 25-30% against it and keep both legs open.`,
  dex: (n, ch, cap) => `Provide $${cap} of two-sided liquidity to ${n}'s deepest pool on ${ch}; a stable pair keeps impermanent loss low.`,
  staking: (n, ch, cap) => `Stake $${cap} of the native staking asset through ${n} on ${ch} and keep the receipt token.`,
  bridge: (n, ch, cap) => `Route $${cap} of USDC through ${n} to ${ch} and leave the balance working in one app on the destination.`,
  yield: (n, ch, cap) => `Deposit $${cap} into the largest ${n} vault on ${ch} and keep the shares; note the yield source.`,
  rwa: (n, ch, cap) => `Mint $${cap} of ${n}'s yield-bearing RWA token on ${ch}; check the minimum ticket first.`,
  perps: (n, ch, cap) => `Deposit $${cap} of USDC margin on ${n} (${ch}) and hold one small position at 2x or less.`,
  cex: (n, ch, cap) => `Use ${n}'s core ${ch} product with $${cap} of real funds so the address lands in its usage set.`,
  other: (n, ch, cap) => `Deposit $${cap} of USDC into ${n} on ${ch} and keep the position open.`,
};

const SECOND: Record<string, (n: string, ch: string) => string> = {
  lending: (n) => `Repay and re-borrow once after two weeks on ${n} to add a second on-chain footprint.`,
  dex: (n) => `Add a smaller second position to a different ${n} pool to widen your footprint.`,
  staking: (n) => `Top the stake up once after two weeks rather than depositing everything on day one.`,
  bridge: (n) => `Bridge a smaller amount back the other way through ${n} so both directions are recorded.`,
  yield: (n) => `Compound the vault once: claim its yield and re-deposit through ${n}.`,
  rwa: (n) => `Reinvest the yield payout once through ${n} to log a second interaction.`,
  perps: (n) => `Close and reopen the position once after a week; never hold leverage you cannot margin.`,
  cex: (n) => `Make one repeat transaction on ${n} a week later to log a second usage record.`,
  other: (n) => `Make one repeat interaction on ${n} a week later: a deposit, a swap or a vote.`,
};

/** The full step plan. Farmable rows carry the $/hr arithmetic as explicit steps. */
export function farmStepsFor(p: SnapshotProtocol, age: number, impliedUsd: number, verdict: Verdict, oddsPct: number | null, isExcluded: boolean): string[] {
  const family = familyBand(p.category);
  const chain = p.chains[0] ?? 'its main chain';
  const cap = verdict.capital_usd;
  const band = bandName(p.chains);

  if (isExcluded) {
    return [
      `Add ${p.name} to a watch list and check its TVL monthly: it sits under the floor at $${p.tvl_usd.toLocaleString('en-US')}, so capital deployed here cannot be recovered by any realistic airdrop. Cost: free. Time: 5 min to set an alert.`,
      `Read ${p.name}'s docs once to learn what would have to grow for it to clear the floor (product launch, incentives, a chain migration). Cost: free. Time: 15 min.`,
      `Re-run the check if its TVL crosses $${(p.tvl_usd * 2).toLocaleString('en-US')}; a doubling is the cheapest early signal of a real campaign. Cost: free. Time: 10 min monthly.`,
    ];
  }

  const steps: Step[] = [
    {
      text: `Open a dedicated wallet for ${p.name} farming only and fund it from your main wallet, never straight from an exchange withdrawal.`,
      cost: `${band}`,
      time: '10 min',
    },
  ];

  if (oddsPct !== null) {
    steps.push({
      text: CORE[family]!(p.name, chain, cap),
      cost: `$${cap} capital + ~$${verdict.gas_usd} gas across ${verdict.tx_count} transactions`,
      time: `${verdict.hold_days} days deployed, ~15 min to enter`,
    });
    steps.push({
      text: SECOND[family]!(p.name, chain),
      cost: `~$${(verdict.gas_usd / verdict.tx_count).toFixed(2)} per extra transaction`,
      time: '10 min',
    });
    steps.push({
      text: `Keep the position open ${verdict.hold_days} days: the protocol has run ${age} days without a token and the cohort odds are ${oddsPct}%, so the verdict is $${verdict.net_per_hour}/hr net ($${verdict.expected_reward_usd} expected − $${verdict.cost_total_usd} cost over ${verdict.active_hours}h).`,
      cost: `$${verdict.opportunity_usd} opportunity cost while deployed ($${cap} × 8%/yr × ${verdict.hold_days}d)`,
      time: `${verdict.hold_days} days, passive`,
    });
    steps.push({
      text: `Breakeven check before you enter: the launch would need an implied FDV of $${(verdict.breakeven_implied_usd ?? 0).toLocaleString('en-US')} for the expected reward to cover cost; the model's point estimate of $${impliedUsd.toLocaleString('en-US')} sits ${(impliedUsd >= (verdict.breakeven_implied_usd ?? 0) ? 'above' : 'below')} that line, so the trade only pays if the estimate holds.`,
      cost: 'free',
      time: '5 min',
    });
  } else {
    steps.push({
      text: CORE[family]!(p.name, chain, cap),
      cost: `$${cap} capital + ~$${verdict.gas_usd} gas across ${verdict.tx_count} transactions`,
      time: '~15 min to enter',
    });
    steps.push({
      text: SECOND[family]!(p.name, chain),
      cost: `~$${(verdict.gas_usd / verdict.tx_count).toFixed(2)} per extra transaction`,
      time: '10 min',
    });
    steps.push({
      text: `The token already trades, so this is a yield position, not an airdrop: ${verdict.formula}`,
      cost: `$${verdict.fee_usd} round-trip fees on $${cap}`,
      time: `${verdict.hold_days} days, passive`,
    });
  }

  steps.push({
    text: `Track ${p.name}'s docs, governance forum or X account for a token announcement; claim only from links the team publishes, never from a DM.`,
    cost: 'free; never pay anyone to claim',
    time: '10 min a week',
  });
  steps.push({
    text: `Log wallet, dates, amounts and tx hashes as you go so you can prove history or unwind fast.`,
    cost: 'free',
    time: '5 min after each action',
  });

  return steps.slice(0, 7).map(stepString);
}
