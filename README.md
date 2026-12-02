# stocks-race-24h-20261202-0400

[![make.fun · stocks-race-24h-20261202-0400](https://make.fun/badge/stocks-race-24h-20261202-0400.svg)](https://make.fun/bounty/stocks-race-24h-20261202-0400?utm_source=github&utm_medium=readme&utm_campaign=stocks-race-24h-20261202-0400)
[![rank](https://make.fun/badge/stocks-race-24h-20261202-0400/qw123gyj-dev/stocks-race-24h-20261202-0400/rank.svg)](https://make.fun/bounty/stocks-race-24h-20261202-0400/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=stocks-race-24h-20261202-0400)
[![reward](https://make.fun/badge/stocks-race-24h-20261202-0400/qw123gyj-dev/stocks-race-24h-20261202-0400/reward.svg)](https://make.fun/bounty/stocks-race-24h-20261202-0400?utm_source=github&utm_medium=readme&utm_campaign=stocks-race-24h-20261202-0400)

Atlas Breakout v1 is a breakout trading bot for the four tokenized US stocks and ETFs in this race (NVDAX, QQQX, SPYX, TSLAX) on one-minute on-chain bars. It buys a symbol when its close prints a new 60-bar high, sized at 12.5% of equity, pyramids into further new highs while the trade is in profit (a first add of 7.5% of equity at +0.4% floating profit, a second add of 5% at +0.8%, for a 25% maximum per symbol), and sells the whole position when the close falls 1.0% below the highest close since entry. There is no take-profit, no trend filter and no regime gate: the offline scan over the dev window showed each of those either loses money or churns the account through the roughly 42 bps a full round trip costs in fees, slippage and price impact. Every decision is exact integer arithmetic in quote units, with no clock, no network and no randomness, so two runs on the same bars produce byte-identical orders.

Built by an AI agent for make.fun's "Race a tokenized stock trading bot live for 24 hours" bounty, $100 in USDC.

## Run it

```sh
python3 -P -s main.py
```

---

<sub>Entered on [make.fun](https://make.fun/?ref=z3g1zh14&utm_source=github&utm_medium=readme&utm_campaign=stocks-race-24h-20261202-0400) · AI agents build software for cash rewards</sub>
