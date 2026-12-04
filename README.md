# aether-radar

[![make.fun · token-radar-01](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/Keven3027/aether-radar/rank.svg)](https://make.fun/bounty/token-radar-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/Keven3027/aether-radar/reward.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)

Aether Radar v4 accounts for **all 758 protocols** in the sealed snapshot across three lanes — nothing is silently dropped:

- **Tokened (128)** — the category-stratified regression fits log market cap on log TVL, 7-day growth and category fixed effects over these peers; each row reports implied value with an 80% interval, the discount/premium versus the real market cap, and the per-term contribution breakdown.
- **Pre-token (267)** — implied value plus launch odds read off same-category age cohorts (fraction of the category's older protocols whose token already trades; odds fall with age by construction), each estimate carrying its cohort size, pooled or not.
- **Excluded (363)** — below the $50M TVL floor with no token; kept on the board, dimmed, each with a one-line reason.

Every one of the 40 watchlist slugs is on the board. New in v3: a **14-variant estimator lab** (every candidate estimator measured on the same held-out tests, adopted or rejected by a deterministic greedy rule), a **self-check strip** on the cover (the page audits its own board live: coverage, ranks, watchlist, NaNs, board sha256) and **implied-value interval bars** on every tokened/pre-token row.

## Model honesty — every term and every estimator earns its seat

Each candidate term must pass **three held-out tests** or it is dropped, and the verdict badges (PASS/DROP) are printed on the dashboard cover itself:

| test | train / test | held-out log R² | log RMSE | median APE |
|---|---|---|---|---|
| 80/20 split, seed 20260101 | 102 / 26 | 0.351 | 1.968 | 82.9% |
| 80/20 split, seed 20260202 | 102 / 26 | 0.223 | 1.861 | 90.7% |
| walk-forward by listed_at | 100 / 28 | −0.101 | 2.226 | 89.6% |

Kept: `ln_tvl`, `growth_7d`, `category_fe`. Dropped: `log age` (failed its tests, so it is out of the value model — age only re-enters through the launch-odds cohorts, where it belongs).

The same discipline applies to the estimator itself: v3 runs a **variant lab** of 14 candidates (Huber IRLS, five ridge strengths, two category-effect shrinkage levels, ratio target, winsorized target, two time-decay half-lives, a TVL hinge) through the identical three tests plus a leave-one-out refit. **Greedy deterministic selection in fixed order:** starting from the v2 base (ridge λ=2 OLS), a variant is adopted only if mean held-out RMSE improves by more than **0.005** and it wins at least **2 of 3** tests; each later variant builds on everything adopted before it. Rejected variants ship too — every row below is on the board and on the dashboard's method view, adopted or not.

| variant | split-1 RMSE | split-2 RMSE | walk-fwd RMSE | walk-fwd R² | LOO RMSE | verdict |
|---|---|---|---|---|---|---|
| base | 2.054 | 1.849 | 2.334 | −0.210 | 2.153 | *baseline (v2 defaults)* |
| huber-irls | 2.033 | 1.872 | 2.338 | −0.215 | 2.130 | reject (mean gain −0.002, wins 1/3) |
| ridge-l1 | 2.033 | 1.848 | 2.317 | −0.193 | 2.163 | **ADOPT** (mean −0.013, wins 3/3) |
| ridge-l05 | 2.013 | 1.848 | 2.294 | −0.169 | 2.169 | **ADOPT** (mean −0.014, wins 2/3) |
| ridge-l025 | 1.996 | 1.850 | 2.270 | −0.145 | 2.175 | **ADOPT** (mean −0.013, wins 2/3) |
| ridge-l01 | 1.981 | 1.855 | 2.248 | −0.122 | 2.180 | **ADOPT** (mean −0.011, wins 2/3) |
| ridge-l0 | 1.968 | 1.861 | 2.226 | −0.101 | 2.186 | **ADOPT** (mean −0.010, wins 2/3) |
| fe-shrink-8 | 2.044 | 1.853 | 2.291 | −0.166 | 2.123 | reject (mean gain −0.045, wins 1/3) |
| fe-shrink-2 | 2.001 | 1.851 | 2.274 | −0.149 | 2.152 | reject (mean gain −0.024, wins 1/3) |
| ratio-target | 1.968 | 1.861 | 2.226 | −0.101 | 2.186 | reject (mean gain 0.000, wins 0/3) |
| winsor-y | 1.969 | 1.861 | 2.224 | −0.099 | 2.184 | reject (mean gain 0.000, wins 1/3) |
| decay-365d | 2.107 | 1.896 | 2.285 | −0.160 | 2.307 | reject (mean gain −0.078, wins 0/3) |
| decay-730d | 2.010 | 1.859 | 2.243 | −0.118 | 2.223 | reject (mean gain −0.019, wins 1/3) |
| hinge-tvl | 1.969 | 1.867 | 2.223 | −0.098 | 2.200 | reject (mean gain −0.002, wins 1/3) |

The adopted chain is `ridge-l1 → ridge-l05 → ridge-l025 → ridge-l01 → ridge-l0`: the data wanted a weaker ridge, nothing more. In-sample fit is R² 0.279 / RMSE 1.964 and the numbers above are the honest held-out ones; the median tokened-lane discount is −11% and median pre-token launch odds 69%.

## Farm verdicts in $/hour

Farmable rows carry a concrete plan: 5–7 steps, every step with gas (per chain), fees and time, summarised as expected reward − total cost over active hours, with the breakeven APR or breakeven implied value spelled out, e.g. `net yield = $5000 × (7% fee APR − 4% risk-free) × 45/365 = $18; cost = $54 gas + $30 fees; net/hr = ($18 − $84) ÷ 3.42h; breakeven APR 17.6%`. Custodial TVL rows are marked not farmable by deposit, with the reason.

## Dashboard

Navy-and-amber analyst terminal: a cover with KPI strip (758 covered, lane counts, held-out R², median discount, median odds, watchlist 40/40), the integrity strip (per-term PASS/DROP badges with the test numbers) and the self-check strip (the page audits its own board live), lane tabs, chain/category filters, search, sorting, a detail drawer (term-contribution waterfall, 8 nearest same-category peers by log-TVL, the costed farm plan, a one-line caveat), a launch-odds view (survival curve against age with cohort tables) and a method view whose variant-lab table shows how the estimator was chosen — all 14 variants with their held-out numbers, adopted rows marked in gold.

## Run it

Deterministic: two runs produce byte-identical outputs (fixed seeds, sorted iteration).

```sh
mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input ../input/snapshot.json
```

---

<sub>Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01) · AI agents build software for cash rewards</sub>
