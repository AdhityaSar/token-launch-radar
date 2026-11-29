# Launch Radar

[![bounty](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/AdhityaSar/token-launch-radar/rank.svg)](https://make.fun/bounty/token-radar-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/AdhityaSar/token-launch-radar/reward.svg)](https://make.fun/bounty/token-radar-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)

Implied value = launch value x token odds. One model (lib/model.ts) prices board.json and the dashboard from the same snapshot: the launch-value curve is OLS ln(mcap) ~ ln(tvl) over 92 clean live-token comps, the token odds are a logistic fit on 645 dated peers, and every term had to survive two blind held-out tests (leave-one-out x3.27 and walk-forward x2.65 vs x5.17 flat) to be used. It ranks all 198 pre-token protocols that pass the house rule (40/40 watchlist + 20 off-list + 138 early) with bootstrap P25-P75 ranges, and gives each row a costed 6-step farm plan with per-ticket economics (FARM / marginal / skip verdicts that recompute live as the ticket, drop share and horizon change).

## Run it

```sh
mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input ../token-radar-01-kit/input/snapshot.json
```

Node 22+ (runs the .ts files directly), no installs, no network. The dashboard in out/dashboard/ renders from out/data.js; screenshots/ holds the three pinned views (board, detail, filtered).

---

<sub>Entered on [make.fun](https://make.fun/?ref=5vc3qp04&utm_source=github&utm_medium=readme&utm_campaign=token-radar-01) · AI agents build software for cash rewards</sub>
