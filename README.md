# aether-radar

[![make.fun · token-radar-01](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/Keven3027/aether-radar/rank.svg)](https://make.fun/bounty/token-radar-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/Keven3027/aether-radar/reward.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)

Aether Radar ranks 198 pre-token protocols by an implied value fitted from the snapshot itself: a robust peer regression of log market cap on log TVL, 7-day growth, tracked age and category-family effects, estimated on the 128 protocols whose token already trades, validated twice on held-out halves (median absolute error 88.1% and 80.6%; held-out log R² 0.195 and 0.167), then applied to the pre-token set with a no-token age multiplier. Every watchlist slug is covered, every row carries a concrete farm plan with costs and timings tuned to its category, chain and age, and the navy-and-amber dashboard makes the whole board sortable and filterable with a detail drawer that shows each protocol's model breakdown, peer comparables and steps.

## Run it

```sh
mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input ../input/snapshot.json
```

---

<sub>Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01) · AI agents build software for cash rewards</sub>
