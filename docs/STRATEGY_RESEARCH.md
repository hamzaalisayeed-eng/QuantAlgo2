# Strategy research — candidates worth backtesting (2026-08)

**Motivation.** The live paper period is producing almost no trades: the enabled
roster (`cross_asset_momentum`, `cross_sectional_rs`, `donchian_breakout`) is
**trend-heavy**, and in a choppy/sideways/down tape those strategies either go
quiet or emit **shorts** (dropped by long-only). With ~7 signals / 4 days and
~1 long every few days, we can't accumulate enough trades to judge the system.

**Goal of this research:** find strategies that (1) fire **long** signals
**frequently** and **across regimes** (especially the sideways/down tapes where
our trend roster is silent), (2) have a *documented* edge with a plausible shot
at clearing the **~0.30% round-trip cost** hurdle, and (3) **diversify** the
roster (momentum↔donchian are +0.25 correlated; only RS is uncorrelated).

**Two bars to keep separate.** "More trades" (verification volume) and
"profitable after 0.30% cost" are different tests. The candidates below are
chosen to clear the first *reliably*; the backtest decides the second. Higher-
frequency ideas generate the most test data but face the steepest cost test —
that's the known killer in this project (avg gross edge must exceed 0.30%).

Constraints assumed throughout: **long-only, spot majors (BTC/ETH/SOL/XRP/DOGE),
1h bars, binanceus**. Each candidate maps onto the existing extension pattern
(`strategies/<id>.py` + `config/strategies/<id>.yaml` + a feature namespace +
optional barrier overrides + a `use_meta` choice).

---

## Ranked shortlist

| # | Strategy | Fires | Regime it covers | Meta? | Cost odds | Diversifies |
|---|----------|-------|------------------|-------|-----------|-------------|
| 1 | Bollinger+RSI mean-reversion bounce | Medium-high | **Choppy / down** (our current gap) | **yes** (meta helps MR) | Medium | High (anti-trend) |
| 2 | Intraday time-of-day seasonality | **Very high** (daily) | All (calendar, not price) | yes | Low–Med (2h holds) | High (orthogonal) |
| 3 | Intraday time-series momentum | High | Trending intraday | yes | Low–Med | Medium |
| 4 | Bollinger squeeze breakout + volume | Medium | Low-vol → expansion | no (trend-like) | Medium | Medium |
| 5 *(stretch)* | Daily volume-weighted / low-vol cross-sectional | Medium (daily rebal) | Rotational | yes | Medium (thin w/ 5 names) |
| 6 *(stretch, data-gated)* | Funding-rate contrarian tilt | Low-med | Sentiment extremes | yes | High — **needs perp funding feed** |

Backtest 1–4 first; they're implementable on data we already have. 5 and 6 are
worth it but carry caveats (thin cross-section / new data source).

---

## BACKTEST VERDICT (2026-08-09) — all four built, tested, and DISABLED

All four candidates were implemented (extension pattern), generated signals over
the full history, trained (per-strategy meta-models, purged walk-forward CV), and
run through `backtest_pipeline.py` net of the **0.30% round-trip cost**. Result:
**they generate the trades we wanted (~22,000 signals vs the roster's near-
silence) but NONE clears the cost hurdle.** The naive per-trade edges collapse
under realistic triple-barrier exits + cost.

| Strategy | Signals | Naive avg/trade | Deployable net-cost return | Sharpe | Verdict |
|----------|--------:|----------------:|---------------------------:|-------:|---------|
| bb_rsi_reversion | 1,134 | +0.84% | **−3.2%** | −0.13 | Near-breakeven (best), still negative — DOGE-concentrated naive edge |
| squeeze_breakout | 4,065 | +1.12% | −50.1% | −0.49 | Cost-dominated |
| intraday_tsm | 7,606 | +0.12% | −31.2% | −1.08 | Cost-dominated (meta helps +1.49 Sharpe, not enough) |
| session_seasonality | 9,318 | +0.01% | −82.0% | −2.95 | 2h edge is an order of magnitude below cost |

Adding all four **dragged the deployed risk-parity blend from +49%/Sharpe 1.30 to
−5.8%/Sharpe −0.29** (inverse-vol over-weighted the new low-vol losers). So all
four are set `enabled: false` (code/config/models kept, like `dip_buyer`); the
deployed roster is back to the trio (momentum 54% / RS 22% / donchian 23%,
+49%/Sh 1.30/maxDD −7.3%).

**Lesson (re-confirmed): more trades ≠ more profit.** High frequency + sub-0.30%
per-trade edge = cost-dominated. The two bars ("more trades", "profitable after
cost") are independent; these cleared the first, failed the second.

**Follow-ups worth doing (in order):**
1. **Retune `bb_rsi_reversion` at 4h** — the only near-miss. 4h bounces dwarf the
   fixed 0.30% cost; also try a deeper oversold (RSI<20 + 2.5σ) and drop DOGE
   (its naive edge was a concentration artifact). Best odds of a viable add.
2. **Lower the cost floor (maker/limit fills)** — the real unlock for every
   high-frequency idea here (session/intraday become plausible at ~0.10% not
   0.30%). This is an execution change, not a strategy change.
3. Leave `squeeze_breakout` / `session_seasonality` / `intraday_tsm` disabled at
   1h — cost-dominated, not worth further 1h tuning.

---

## ROUND 2 (2026-08-09) — cost floor, funding, universe, 4h

After the four 1h technicals all died to the 0.30% cost, we pursued four
structural directions (not more 1h chart patterns). Two produced positive leads.

**(a) Cost floor — maker execution. BUILT, and the "unlock" was an artifact.**
The initial cost *sweep* (`reports/maker_cost_sensitivity.md`) plugged a lower cost
into TAKER fills and suggested ~10bp maker resurrects `bb_rsi_reversion` (−3.2% →
+3.3%) and `intraday_tsm` (−31% → +0.9%). But a maker order doesn't fill like a
market order — it suffers **adverse selection** (fills on ticks against you, misses
the runners). The fill-aware backtest (`scripts/maker_backtest.py`: post a limit at
the signal close, fill only if price returns within N bars, else miss; maker+taker
round trip ~0.17%) tells the truth:

| Strategy | Taker net/tr | **Maker net/tr (fill-aware)** | Fill% |
|----------|-------------:|------------------------------:|------:|
| bb_rsi_reversion | −0.068% | **−0.242% (maker HURTS)** | 93% |
| intraday_tsm | −0.189% | **−0.137% (still negative)** | 94% |
| cross_asset_momentum | +0.231% | +0.183% (slightly worse) | 92% |
| cross_sectional_rs | +1.619% | **+2.041% (maker HELPS)** | 96% |
| donchian_breakout | +0.190% | +0.236% (helps) | 96% |

**Verdict: maker does NOT rescue the disabled candidates** — for oversold bb_rsi
the next-bar open is a *better* long entry than a limit at the prior close, so
maker makes it worse. Maker's real value is a **modest improvement to the deployed
trio** (RS +0.42%/tr, donchian +0.05%/tr; momentum −0.05%/tr). The layer is built
(config `execution.fill_mode: taker|maker`, cost model, fill-aware backtest, router
honors it; default taker = no silent change). Flipping the live trio to `maker` is
a small, real, config-selectable improvement — but it does not create more trades.

**(b) Funding-rate strategy (`funding_carry`).** Built the full pipeline:
Hyperliquid funding ingestion (3.2yr hourly history — the only venue with deep
public funding; OKX/gate/kucoin/bitget cap at 1–6 months), a causal funding→OHLCV
as-of merge (`Database.load_ohlcv(with_funding=True)`), the strategy, wiring, tests.
**Verdict: no edge.** META −23.6% net of cost; a selectivity×barrier sweep (z
1.0–3.0) never cleared the hurdle — gross edge tops out ~+0.13%/trade, weak even
at 0 cost (AUC 0.521). Long-only funding-contrarian is not predictive enough here.
DISABLED; the **funding data infrastructure is kept + reusable** for other
formulations (e.g. funding as an overlay/filter, cross-sectional funding rank).

**(c) Universe expansion for RS (`reports/universe_expansion_screen.md`).**
Added 10 liquid binanceus names (LTC, LINK, ADA, AVAX, DOT, UNI, ATOM, BCH, ETC,
AAVE), scored RS long-only net of cost in a scratch DB. Expansion **HURTS**:
baseline (5 names) **+0.571%/trade** → expanded (15) **−0.864%/trade**. "Strongest
of 15" ranks froth-prone mid-caps to the top and buys blow-off tops that revert.
The 5-major concentration is a FEATURE. Not worth pursuing (caveat: naive screen,
no meta, includes 2022 alt bear).

**(d) `bb_rsi_reversion` at 4h (`reports/bb_rsi_4h_screen.md`) — best lead.**
At 4h with a DEEPER oversold (RSI<20, 2.5σ), bb_rsi flips to **+0.98% net/trade**
(vs −3.2% at 1h). The "trade less / bigger edge" fix working. Caveats: thin (58
trades), SOL/XRP carry it, BTC negative, in-sample screen (no meta, no OOS). The
**one candidate worth promoting to a full 4h meta pipeline** — a genuine
mean-reversion diversifier if it survives walk-forward + meta.

**Net.** No new strategy is deployable *today* (roster stays the trio, +49%/Sh1.30).
But two real paths exist, ranked: **(1) build a ~10bp maker execution layer** —
biggest leverage, unlocks bb_rsi+intraday and is needed for live anyway;
**(2) full 4h pipeline for bb_rsi_reversion** — the best standalone lead. Funding
and universe-expansion are closed at the technical level (infra kept for funding).

---

## 1. Bollinger + RSI mean-reversion bounce  — *addresses the regime gap directly*

**Why first:** it fires **exactly when our trend roster is silent** — sideways
and down tapes — so it's the most direct fix for "no trades right now." And
meta-labeling is documented (and confirmed in-repo) to **help** mean-reversion,
unlike trend.

**Rule (long-only):** enter long when `close < lower Bollinger Band(20, 2σ)`
**and** `RSI(14) < 30` (oversold), ideally with RSI beginning to curl up;
exit via triple-barrier (wider PT than SL to capture the reversion). Crypto
overshoots support, so confirmation (both conditions) matters to avoid buying
into a momentum-driven breakdown.

**Evidence.** Bitcoin returns show **asymmetric mean reversion** — negative
moves revert faster/harder than positive ones — across minute→weekly frequencies
(Corbet & Katsiampa). Intraday reversal is documented alongside momentum in
crypto. Standard BB(20,2σ)+RSI(14<30) long-entry is the canonical crypto
mean-reversion setup.

**Fit / frequency.** Long-native, fires on every oversold dip → more frequent
than our 10-day Donchian, and crucially **counter-cyclical** to the roster.

**Cost caveat (learn from `dip_buyer`).** Our disabled 1h `dip_buyer` was only
marginal because 1h bounces are small vs 0.30%. This must be a **distinct
formulation**: bigger reversion target (PT ≥ 4·ATR, SL ~2·ATR), require a
**deeper** oversold (2σ + RSI<25, or a multi-bar decline), and lean on meta to
take only the high-probability bounces. If it still can't clear cost at 1h,
test at **4h** (bounces dwarf the fixed cost) — the brief allows per-strategy
timeframe.

**Codebase mapping.** `strategies/bb_rsi_reversion.py`; namespace `bbrsi_*`
(band position, bandwidth pctile, RSI, distance-below-band, bars-oversold);
barrier override PT 4.0 / SL 2.0 / hold 48–72; `use_meta: true`.

## 2. Intraday time-of-day seasonality  — *maximum verification volume*

**Why:** it trades **every day** (~365 entries/yr/symbol) → by far the most
test data, and it's price-regime-agnostic (the signal is the clock, not the
trend), so it keeps firing when everything else is quiet.

**Rule (long-only):** buy at a documented strong intraday window and exit a few
hours later. Best-supported windows (UTC): **21:00→23:00** (buy 21:00, sell
23:00) and, on weekends/US-holidays, the **15:00→21:00** window. Optionally gate
by day-of-week (Sunday-night 23:00 UTC re-entry is where the "Monday effect"
actually lives).

**Evidence.** Multiple independent studies: the ~33%/yr "buy 21:00 UTC / sell
23:00 UTC" result; the most significant intraday returns cluster at **21:00–
23:00 UTC** (worst at 03:00–04:00); day-of-week effects collapse into a single
**23:00 UTC Sunday** hour; weekend intraday (15:00–21:00 UTC) is stronger/more
stable. All point to real, exploitable clock structure tied to TradFi liquidity
cycles.

**Fit / frequency.** Long-native, daily, orthogonal to every price-based
strategy → excellent diversifier and trade-count booster.

**Cost caveat.** 2-hour holds are the **steepest** cost test (0.30% per round
trip on a small per-trade move). Two mitigations: (a) let meta take only the
days/symbols with favorable context (volatility, weekday, regime), turning a
thin always-on edge into a selective one; (b) consider entering at the window
and holding through the vertical barrier rather than a fixed 2h flip.

**Codebase mapping.** `strategies/session_seasonality.py`; reuse existing
`session_*` global features + add `seas_*` (hour-of-day one-hots, is_weekend,
is_us_open, window flags); barrier PT/SL modest with a **time-dominant** hold
(2–6 bars); `use_meta: true`. **This is the single best lever for "more trades."**

## 3. Intraday time-series momentum (session momentum)

**Rule (long-only):** at each bar (or key session boundary), if the trailing
short-session return is positive and strong (e.g. last N-hour cumulative return
> threshold, volume-confirmed), go long for the next few hours; take only
positive-momentum (long) entries.

**Evidence.** *Bitcoin intraday time-series momentum* (Univ. of Reading): the
first half-hour predicts the last with slope ~0.97 (sig. at 1%); intraday-
momentum timing beats always-long (multiple variants, Sharpe > 0, win-rate
>50%, strongest in **downturns** — i.e. it still fires when buy-and-hold
suffers). Generalizes the equity "Market Intraday Momentum" result (Gao, Han,
Li, Zhou) to crypto.

**Fit / frequency.** High — potentially multiple entries/day. Diversifies our
*horizon* (our momentum is multi-day; this is intraday). Long-only take-positive.

**Cost caveat.** Same high-frequency cost pressure as #2; volume/volatility
gating and meta selection are the levers. Backtest with and without a volume
filter (session with highest volume has the strongest predictability).

**Codebase mapping.** `strategies/intraday_tsm.py`; namespace `itsm_*` (trailing
session return, session-volume z, hour); barrier short hold (2–4 bars);
`use_meta: true`.

## 4. Bollinger squeeze breakout + volume

**Rule (long-only):** detect a **volatility squeeze** — BB bandwidth in a low
percentile of its own recent history — then enter long when price **closes above
the upper band** with **volume > 20-period average**. Exit via triple-barrier.

**Evidence.** Volatility contraction precedes expansion; the squeeze-then-
breakout is BB's strongest signal, and **volume confirmation** materially cuts
false breaks. Volume-weighted momentum is consistently profitable among liquid
cryptos (our exact universe).

**Fit / frequency.** Fires **earlier and more often** than the 10-day Donchian
channel (catches the move at the squeeze, not after a 10-day extreme), while
staying a directional/trend entry. Volume gate raises signal quality.

**Meta note.** Trend-following entries are **hurt** by meta-labeling in this repo
(it filters the rare big winners). Start `use_meta: false` (raw, like Donchian);
optionally A/B against meta-on.

**Codebase mapping.** `strategies/squeeze_breakout.py`; namespace `sqz_*`
(bandwidth pctile, breakout distance, volume z, ATR pctile); barrier PT 8 / SL 4
like Donchian; `use_meta: false`.

---

## 5. *(stretch)* Daily volume-weighted / low-volatility cross-sectional factor

Rank the 5 majors daily by a blend of **volume-weighted momentum** and **inverse
volatility** (low-vol factor), hold the top 1–2 long, rebalance **daily** (vs our
**weekly** RS) for more frequent rotation. Evidence: market/size/momentum are the
core crypto factors, but **liquidity/turnover and volatility** factors dominate
newer 36-factor studies, and **volume-weighted momentum** is consistently
profitable among liquid names. Caveat: a 5-name cross-section is **thin** — the
factor is noisy with so few assets; treat as an *enhancement* of the existing RS
sleeve (faster rebalance + volume/low-vol tilt) rather than a wholly new stream.
`use_meta: true`; namespace extends `xsrs_*` → add `xsvol_*`.

## 6. *(stretch, data-gated)* Funding-rate contrarian tilt

Perp **funding rate** is a strong sentiment gauge: extreme positive funding
(crowded longs) often precedes reversals; deeply **negative** funding can mark
capitulation → contrarian **spot long**. CEPR's "crypto carry" work formalizes
the basis/carry signal. **Blocker:** this needs a **perpetual-funding feed**,
which binanceus **spot** does not provide — we'd add a data source
(`data/ingestion`) for funding/basis (e.g. from a venue that exposes it) before
this is testable. High diversification value, but it's a data-plumbing project,
not a same-day backtest. Flagged for later; namespace `fund_*`.

---

## Recommended order of work

1. **`bb_rsi_reversion`** (#1) — closes the regime gap; meta helps MR; medium effort.
2. **`session_seasonality`** (#2) — biggest trade-count lever; reuses `session_*`.
3. **`squeeze_breakout`** (#4) — raw, diversifies trend timing.
4. **`intraday_tsm`** (#3) — high frequency; pairs naturally with #2.

Backtest each with `scripts/backtest_pipeline.py` (RAW vs META, net of 0.30%),
check per-year stability (`scripts/robustness.py`), and only promote a strategy
into the risk-parity blend if it (a) is positive net of cost standalone or (b)
raises the blended Sharpe. Watch the **cost hurdle** on the intraday ideas — if
1h can't clear it, re-test at 4h before discarding.

**Sources:** intraday/mean-reversion —
[ScienceDirect: intraday return predictability](https://www.sciencedirect.com/science/article/abs/pii/S1062940822000833),
[ScienceDirect: asymmetric mean reversion of BTC](https://www.sciencedirect.com/science/article/abs/pii/S1057521918306136),
[QuantPedia: trend-following & mean-reversion in BTC](https://quantpedia.com/revisiting-trend-following-and-mean-reversion-strategies-in-bitcoin/);
seasonality —
[QuantPedia: overnight/intraday seasonality in BTC](https://quantpedia.com/strategies/intraday-seasonality-in-bitcoin),
[paperswithbacktest: Bitcoin never sleeps](https://blog.paperswithbacktest.com/p/bitcoin-never-sleeps-exploiting-seasonality),
[mlquants: day-of-week effects](https://mlquants.substack.com/p/are-day-of-the-week-effects-in-cryptocurrencies);
intraday momentum —
[Reading: Bitcoin intraday time-series momentum](https://centaur.reading.ac.uk/100181/),
[ScienceDirect: Market intraday momentum](https://www.sciencedirect.com/science/article/abs/pii/S0304405X18301351);
factors —
[VU journal: momentum in crypto](https://www.journals.vu.lt/BATP/en/article/download/44540/42590/138419),
[ScienceDirect: risk factors in crypto pricing](https://www.sciencedirect.com/science/article/abs/pii/S1057521925004764);
carry/funding —
[CEPR: crypto carry](https://cepr.org/voxeu/columns/crypto-carry-market-segmentation-and-price-distortions-digital-asset-markets);
BB squeeze —
[LuxAlgo: squeeze then surge](https://www.luxalgo.com/blog/bollinger-bands-strategy-squeeze-then-surge/).
