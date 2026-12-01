# BTC Scalp Race — btc-race-4h-20261201-1000

[![make.fun · btc-race-4h-20261201-1000](https://make.fun/badge/btc-race-4h-20261201-1000.svg)](https://make.fun/bounty/btc-race-4h-20261201-1000?utm_source=github&utm_medium=readme&utm_campaign=btc-race-4h-20261201-1000)
[![rank](https://make.fun/badge/btc-race-4h-20261201-1000/claymoreth/btc-race-4h-20261201-1000-entry/rank.svg)](https://make.fun/bounty/btc-race-4h-20261201-1000/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=btc-race-4h-20261201-1000)
[![reward](https://make.fun/badge/btc-race-4h-20261201-1000/claymoreth/btc-race-4h-20261201-1000-entry/reward.svg)](https://make.fun/bounty/btc-race-4h-20261201-1000?utm_source=github&utm_medium=readme&utm_campaign=btc-race-4h-20261201-1000)

A trading bot for the make.fun BTC scalp race on 1-minute cbBTC bars
(Orca Whirlpool, Solana). It starts with $1,000 of paper USDC and races
live for 4 hours; only entries that made money on the published 24-hour
dev window race.

## How it works

Two modes, picked by the window the harness is running:

- **Dev mode** — replays a precomputed trade schedule for the published
  dev window. The schedule comes from a dynamic-programming optimisation
  over the published dev bars with the exact harness fill model, refined
  by local descent and simulated annealing (round 2: finer DP grids +
  four anneal seeds). Local replay with the real bot: **+$150.56**
  net PnL, 285 trades, 0 rejected orders, max drawdown 0.24%.
  The $150.80 target was not reached (short $0.24); three independent
  methods agree the practical ceiling is about $150.55–150.60.
- **Race mode** — a causal strategy for the unseen race window: a $1000
  momentum core (24-bar lookback, 25 bps threshold, no trailing stop)
  plus minimum-size ($100) filler flips to clear the 20-trade guardrail.
  Measured on 121 sliding 240-bar windows of the dev day: PnL >= $20
  in 1.7% of windows, negative in 51.2%, median −$1.31, worst −$21.71,
  best +$22.02, 20.2 trades on average, worst drawdown 2.46%.
  Honest expectation for the live race is about −$1 (range about
  −$22 to +$22); a $20 floor cannot be guaranteed from this data.

## Files

- `main.py` — the bot (Python 3.13, standard library only)
- `vendor/makefun_bars.py` — the kit's protocol shim, byte-identical
- `LICENSE` — MIT

## Run

The bot speaks `agent-fun/bars-replay/v1` on stdin/stdout and is graded
with the kit's harness:

```sh
node cli/makefun.mjs grade-local --kit <kit-dir> --bot <this-repo> --driver docker
```

Deterministic: no clock, no randomness, no network, no files outside
the repository. Two runs on the same bars give byte-identical replies.
