# Deployment Plan — QuantAlgo

Staged path from the current **paper-only** system to (optionally) live capital.
This document is the go/no-go checklist and the runbook. Nothing here authorizes
real orders — that remains hard-gated (see `execution/exchange_client.py`).

> **Guiding principle:** deploy the *process* long before the *capital*. Run the
> full live loop in paper for weeks, prove it behaves, then risk money in tiny
> increments with hard kill-switches.

---

## 0. Where we are today (honest state)

- **Direction: LONG-ONLY** (`execution.long_only: true`). Spot can't short, so
  short signals are dropped everywhere. This is a net improvement (a losing short
  leg removed) — see numbers below.
- **Strategies (long-only):** three enabled, each **profitable net of 0.30%
  round-trip cost**: `cross_asset_momentum` (meta, +11.4%/Sh 0.43),
  `cross_sectional_rs` (meta, +36.7%/Sh 0.82), `donchian_breakout` (**raw** —
  meta hurts trend-following; long-only +71.7%/Sh 0.73/DD −21.8%, better than its
  long/short +56.3%/0.48/−34%). `mean_reversion_stat_arb` and `volatility_breakout`
  disabled (lose after costs). **Long-only portfolios: operating (per-strategy
  meta/raw) +91.7% / Sharpe 0.77 / maxDD −24%; causal risk-parity blend +49% /
  Sharpe 1.30 / maxDD −7.3%** over ~4.5y OOS. Risk-parity is the deployable one;
  the operating sleeve's −24% DD still wants sizing discipline before live.
- **Meta-model:** works but AUC ≈ 0.53 (weak); the momentum edge rests on a **thin
  275-trade sample** — encouraging, not yet robust.
- **Execution:** paper only. Real order placement is a deliberate `NotImplementedError`.
- **Data/infra:** SQLite, single machine, manual script runs, no scheduler.

## 0b. Milestone 1 — continuous PAPER trading (low risk, do first)

Paper trading uses simulated fills (no real funds), so the bar is *operational*,
not the full live-execution build. To run the system continuously in paper:

**Tasks (in order):**
1. ✅ **Scheduler/runner** — `scripts/run_scheduler.py` (APScheduler): bar loop
   (fetch closed bars → store → signals → meta/risk → paper orders → mark exits),
   health checks every ~20 min, weekly retrain + risk-parity re-weight. Pause/
   resume/stop control (DB `system_control`, dashboard + `scheduler_ctl.py`).
2. ✅ **Restart/crash recovery** — on startup `OrderManager.recover()` rebuilds
   open positions (with barrier prices) and realized P&L from the `orders` table,
   so a restart never loses or double-counts a position.
3. ✅ **Risk-parity sizing in the live router** — `SignalRouter._rp_mult` scales
   each strategy's position by its current causal risk-parity weight (from
   `backtesting.portfolio`, injected by `LiveRunner.refresh_weights` on start and
   after each retrain). Enabled via `decision.size_by_risk_parity` in
   `meta_model.yaml`; neutral (1.0x) when weights are unavailable.
4. ✅ **Discord webhook** — set `DISCORD_WEBHOOK_URL` in `.env` (see §5a). Verify
   delivery with `scripts/test_alert.py`. Alerts persist to the DB regardless.
5. **Live data-path shakedown** — run the loop a few cycles against binanceus;
   confirm incremental bars store with no gaps, signals fire, exits resolve.
   (Smoke-tested: a live tick fetched a real binanceus bar and processed it.)
6. ✅ **Live paper view on the dashboard** — the Overview now shows the live paper
   account (realized equity curve, P&L, open positions) via `/api/live`, distinct
   from the backtest OOS hero above it.
7. **Process supervision** — Task Scheduler (Windows) to keep it alive and
   auto-restart; verify recovery (task 2) on a forced restart. See §0c.

**Paper exit criteria (before considering live):** 4+ weeks running clean, alerts
+ kill-switch verified live, paper equity tracking backtest expectations, no data
gaps or unhandled errors.

## 0c. Running the scheduler (built)

The continuous paper loop is `scripts/run_scheduler.py` (APScheduler): polls for
new closed bars, runs signals → meta/risk → paper orders → exits, health-checks
every ~20 min, and retrains weekly. It rebuilds open positions from the DB on
startup, so a restart is safe.

```powershell
# start (foreground; keeps running until stopped)
.venv\Scripts\python.exe scripts\run_scheduler.py

# control from anywhere (or use the dashboard System view buttons):
.venv\Scripts\python.exe scripts\scheduler_ctl.py status|pause|resume|stop
```
* **pause** = stop trading, stay alive (the everyday switch; reversible).
* **stop**  = shut the process down gracefully.
* State is stored in the DB (`system_control`) and shown in the dashboard top bar
  ("Trading") and System view, with Pause / Resume / Stop buttons.

**Auto-start + auto-restart (runs whenever the PC is on)** — register a Windows
Scheduled Task (run once, elevated):
```powershell
$py = "C:\QuantAlgo2\.venv\Scripts\python.exe"
$action  = New-ScheduledTaskAction -Execute $py -Argument "C:\QuantAlgo2\scripts\run_scheduler.py" -WorkingDirectory "C:\QuantAlgo2"
$trigger = New-ScheduledTaskTrigger -AtLogOn
$set = New-ScheduledTaskSettingsSet -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) `
        -ExecutionTimeLimit 0 -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName "QuantAlgoScheduler" -Action $action -Trigger $trigger -Settings $set
```
It then starts at logon and auto-restarts on crash. A dashboard **Stop** exits the
current process; the next auto-restart comes back **paused** (idle) rather than
looping, so Stop stays effective until you Resume.

## 1. Go / no-go gates (must ALL pass before any live capital)

1. **≥2 strategies profitable net of realistic costs**, each with a positive
   walk-forward Sharpe across *sub-periods* (not just aggregate). No single-sample
   flukes.
2. **Cost realism confirmed against the chosen venue's actual fee tier** (and
   maker vs taker — see §3). Re-run `scripts/cost_sensitivity.py`; the edge must
   survive the venue's real round-trip cost with margin.
3. **Slippage validated** on paper live: compare assumed fill (bar close) vs. the
   next observed trade price over a few weeks; widen `slippage_bps` if optimistic.
4. **4+ weeks of live-paper** with zero unhandled errors, no data gaps, alerts
   firing correctly, and paper P&L tracking backtest expectations within tolerance.
5. **Kill-switch and risk limits exercised** in paper (inject a drawdown; confirm
   halt + critical Discord alert — already covered by `test_injected_failures.py`).

## 2. The live-execution gap (what must be built)

`execution/order_manager.py` simulates fills; going live requires a real
`ExchangeClient.place_order` implementation. Scope:

- **Order type: prefer maker/limit, not market.** This is the single biggest
  lever on viability — maker fees (~0.0–0.1%) vs. taker (~0.1–0.6%) can move the
  system from unprofitable to profitable. Post-only limit orders near the signal
  bar's close, with a timeout → cancel/replace policy.
- **Fill handling:** partial fills, cancels, reconciliation of exchange state vs.
  the local `orders` table on startup (never assume local state is authoritative).
- **Idempotency:** client order IDs so a retry can't double-submit.
- **Balance/position sync:** read actual balances; refuse to exceed them.
- **Exit orders:** the triple-barrier exits (PT/SL/vertical) must become real
  resting orders (bracket) or a monitored close loop, not just simulated marks.

Keep the `mode: live` + `QUANTALGO_ALLOW_LIVE_ORDERS=I_UNDERSTAND` double-gate;
add a third: a per-run `--i-understand-live` CLI flag with an explicit prompt.

## 3. Venue & cost strategy

- **Exchange:** stay on the ccxt abstraction. For US: Kraken (good maker fees,
  reliable API) or Coinbase Advanced; confirm the traded universe is listed.
- **Fees:** target a **maker-fee tier**; the whole edge lives or dies here.
- **Rate limits / auth:** private endpoints need API keys (trade-only, **no
  withdrawal permission**), stored in `.env`, never committed.

## 4. Infrastructure & scheduling

Move from manual scripts to a supervised scheduler (APScheduler in a long-running
process, or OS cron/Task Scheduler):

| Job | Cadence | Script |
|-----|---------|--------|
| Incremental data + signal + score + (paper) trade | every bar (1h) | `run_live.py` loop |
| Health checks → Discord | every 15–30 min | `scripts/health_check.py` |
| Meta-model retrain (rolling) | weekly | `scripts/train_meta_model.py` |
| DB backup | daily | copy `data/storage/quantalgo.db` off-machine |

- **Process supervision:** run under a supervisor (systemd / NSSM on Windows /
  `pm2`) with auto-restart; on restart, reconcile open positions from the exchange.
- **Storage:** SQLite is fine for single-process. If the scheduler and dashboard
  contend, or the DB grows large, move to **Postgres** (the `data.storage.db`
  layer is the only seam to change).
- **Secrets:** `.env` only; set `DISCORD_WEBHOOK_URL` so alerts actually deliver.

## 5. Monitoring in production

- **Discord alerts** (already built): data staleness, feature NaNs, prediction
  collapse, retrain failures, risk breaches, kill-switch. Set `min_severity` so
  routine info doesn't drown criticals.
- **Dashboard** (`run_dashboard.py`): watch equity (paper→live), per-strategy
  meta-value, calibration drift, and the System view for feed/engine health.
- **Drift watch:** if live win-rate/Sharpe diverges from backtest beyond the
  configured threshold, auto-retrain and alert (retraining trigger is in config).

### 5a. Discord webhook setup

1. In Discord: pick a channel → **Edit Channel** (gear) → **Integrations** →
   **Webhooks** → **New Webhook** → name it → **Copy Webhook URL**.
2. Copy `.env.example` to `.env` (`Copy-Item .env.example .env`) and set
   `DISCORD_WEBHOOK_URL=https://discord.com/api/webhooks/...`. `.env` is gitignored;
   never commit the URL (anyone with it can post to your channel).
3. Verify: `.venv\Scripts\python.exe scripts\test_alert.py` — prints `DELIVERED`
   and posts a test message if wired correctly. `min_severity` in `system.yaml`
   gates which severities actually deliver (all persist to the DB regardless).

## 6. Staged rollout

1. **Paper-live (4+ weeks):** full loop on live data, real cadence, $0 risk.
   Gate on §1.
2. **Micro-live:** smallest viable size (e.g. $25–50 positions), one strategy
   (momentum), maker orders. Watch fills/slippage vs. assumptions for 2–4 weeks.
3. **Scale gradually:** raise position sizes and add the second strategy only
   after micro-live P&L and slippage match expectations. Never scale into losses.
4. **Steady state:** weekly review of the dashboard + drift alerts; retrain on
   schedule; keep the kill-switch and per-day drawdown limits tight.

## 7. Risk controls (enforced by `execution/risk_manager.py`)

- Max position size, max concurrent positions, per-strategy exposure — already
  enforced. Set conservative values in `config/system.yaml` for live.
- Daily-drawdown kill-switch → halt + critical alert (verified in tests).
- **Add before live:** a global capital cap, and a manual master-off switch
  (a config flag the loop checks each bar).

## 8. Open risks / honest caveats

- **Thin edge, weak model.** Momentum's +21.5% is one strategy on 275 trades at
  AUC 0.53. Treat live as an experiment sized to lose comfortably, not a proven
  money machine.
- **Backtest ≠ live.** No backtest models the order book; real slippage and
  partial fills will erode the edge. Maker orders may not fill in fast markets.
- **Regime dependence.** OOS spans a crypto bull run; a prolonged bear/chop regime
  is not represented. Watch drift alerts closely.
- **Costs are the margin of safety.** At retail taker fees (~1% round-trip on some
  US venues) nothing here is profitable. Maker execution is not optional.

---

### Pre-flight checklist (copy per go-live decision)
- [ ] ≥2 strategies profitable net of *venue* costs, stable across sub-periods
- [ ] Maker-order execution implemented + reconciliation tested
- [ ] 4+ weeks clean paper-live; alerts + kill-switch verified live
- [ ] Slippage measured and `slippage_bps` calibrated to reality
- [ ] API keys trade-only (no withdrawal), in `.env`, backups running
- [ ] Conservative risk limits + global capital cap set
- [ ] Explicit human sign-off for `mode: live`
