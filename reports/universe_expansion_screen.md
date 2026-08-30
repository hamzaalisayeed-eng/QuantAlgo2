# Universe-expansion screen: cross_sectional_rs (2026-08-09)

**SCREEN ONLY** — naive triple-barrier on a scratch DB (binanceus 1h, 2022-01-01→2026-08-09),
long-only, net of 0.30% round-trip. No meta pipeline; this compares RELATIVE raw signal
quality, not deployable numbers.

**Symbols added beyond the base 5 (BTC, ETH, SOL, XRP, DOGE):** LTC, LINK, ADA, AVAX, DOT,
UNI, ATOM, BCH, ETC, AAVE — all listed on binanceus with full 2022+ history (XRP only from
2023-07). 15 names total, ~40k 1h bars each.

## Result

| config | n long | win% | gross/trade | NET/trade (−0.30%) | sum net | ~annSharpe |
|---|--:|--:|--:|--:|--:|--:|
| **baseline 5, top_k=1** | 239 | 49.8% | +0.871% | **+0.571%** | +137% | 0.40 |
| expanded 15, top_k=1 | 239 | 42.7% | −0.564% | **−0.864%** | −206% | −0.56 |
| expanded 15, top_k=3 | 717 | 47.1% | −0.119% | **−0.419%** | −301% | −0.50 |

## Verdict: NOT worth pursuing — expansion *degrades* RS

Widening the basket makes the signal **worse, not better.** "Strongest of 15" is a lower-
quality long than "strongest of 5": the added mid-caps are more reversal-prone, so ranking
them to the top tends to **buy blow-off tops that then mean-revert** — win rate drops 49.8%→
42.7% and the raw edge flips from +0.87% to −0.56% gross. Raising `top_k` to 3 gets the extra
signal volume the exercise wanted (239→717) but at a **negative** net edge (−0.42%/trade). The
5-major concentration is a **feature** of this strategy, not a limitation — RS wants a few
high-quality names, not more names.

## Caveats
- **Naive screen (no meta).** Deployed RS uses meta-labeling, which selects ~24% of signals and
  lifts +0.87%→+1.62% net. Meta *might* rescue the expanded universe by filtering the froth-
  chasing longs — untested here — but the raw signal degradation is a strong caution.
- **Regime:** the window includes the 2022 alt bear market, where "strongest alt" longs were
  especially punished; part of the expanded-universe loss is that. But regime-robustness is
  exactly what we're screening for.
- If revisited: don't just add names — add *quality-filtered* names (liquidity/market-cap gate),
  or lean harder on meta to filter the low-conviction rotations.
