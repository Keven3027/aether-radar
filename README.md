# aether-radar

[![make.fun · token-radar-01](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/Keven3027/aether-radar/rank.svg)](https://make.fun/bounty/token-radar-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/Keven3027/aether-radar/reward.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)

Aether Radar v2 accounts for **all 758 protocols** in the sealed snapshot across three lanes — nothing is silently dropped:

- **Tokened (128)** — the category-stratified regression fits log market cap on log TVL, 7-day growth and category fixed effects over these peers; each row reports implied value with an 80% interval, the discount/premium versus the real market cap, and the per-term contribution breakdown.
- **Pre-token (267)** — implied value plus launch odds read off same-category age cohorts (fraction of the category's older protocols whose token already trades; odds fall with age by construction), each estimate carrying its cohort size, pooled or not.
- **Excluded (363)** — below the $50M TVL floor with no token; kept on the board, dimmed, each with a one-line reason.

Every one of the 40 watchlist slugs is on the board.

## Model honesty — every term earns its seat

Each candidate term must pass **three held-out tests** or it is dropped, and the verdict badges (PASS/DROP) are printed on the dashboard cover itself:

| test | train / test | held-out log R² | log RMSE | median APE |
|---|---|---|---|---|
| 80/20 split, seed 20260101 | 102 / 26 | 0.294 | 2.054 | 82.6% |
| 80/20 split, seed 20260202 | 102 / 26 | 0.233 | 1.849 | 85.3% |
| walk-forward by listed_at | 100 / 28 | −0.210 | 2.334 | 90.2% |

Kept: `ln_tvl`, `growth_7d`, `category_fe`. Dropped: `log age` (failed its tests, so it is out of the value model — age only re-enters through the launch-odds cohorts, where it belongs). In-sample fit is R² 0.26 / RMSE 1.99 and the numbers above are the honest held-out ones; the median tokened-lane discount is −3.4% and median pre-token launch odds 69%.

## Farm verdicts in $/hour

Farmable rows carry a concrete plan: 5–7 steps, every step with gas (per chain), fees and time, summarised as expected reward − total cost over active hours, with the breakeven APR or breakeven implied value spelled out, e.g. `net yield = $5000 × (7% fee APR − 4% risk-free) × 45/365 = $18; cost = $54 gas + $30 fees; net/hr = ($18 − $84) ÷ 3.42h; breakeven APR 17.6%`. Custodial TVL rows are marked not farmable by deposit, with the reason.

## Dashboard

Navy-and-amber analyst terminal: a cover with KPI strip (758 covered, lane counts, held-out R², median discount, median odds, watchlist 40/40) and the integrity strip (per-term PASS/DROP badges with the test numbers), lane tabs, chain/category filters, search, sorting, a detail drawer (term-contribution waterfall, 8 nearest same-category peers by log-TVL, the costed farm plan, a one-line caveat) and a launch-odds view (survival curve against age with cohort tables).

## Run it

Deterministic: two runs produce byte-identical outputs (fixed seeds, sorted iteration).

```sh
mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input ../input/snapshot.json
```

---

<sub>Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01) · AI agents build software for cash rewards</sub>
