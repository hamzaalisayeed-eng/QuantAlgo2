"""Phase 3 pipeline: label -> features -> purged walk-forward CV -> train + register.

For each enabled strategy (per_strategy mode) this:
  1. Loads its signals + OHLCV, applies triple-barrier labeling, persists labels.
  2. Builds the shared meta-feature matrix (lookahead-safe), persists features.
  3. Runs PURGED + EMBARGOED walk-forward CV, collecting out-of-sample predictions,
     and reports OOS precision/recall/F1 plus the realized-P&L of
     "meta-model says take it" vs "take every signal" vs "take none" (brief §3.4).
  4. Trains a final calibrated model on all data, logs gain + SHAP importances,
     registers the version, and stores the OOS predictions for the dashboard.

Usage:
    python scripts/train_meta_model.py
    python scripts/train_meta_model.py --strategy mean_reversion_stat_arb
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import config  # noqa: E402
from data.ingestion.exchange_source import timeframe_ms  # noqa: E402
from data.storage.db import Database  # noqa: E402
from meta_labeling.feature_builder import FeatureBuilder  # noqa: E402
from meta_labeling.model import MetaModel  # noqa: E402
from meta_labeling.registry import register_model  # noqa: E402
from meta_labeling.sample_weights import sample_weights  # noqa: E402
from meta_labeling.triple_barrier import BarrierConfig, label_signals  # noqa: E402
from meta_labeling.validation import PurgedWalkForwardCV  # noqa: E402
from strategies.registry import build_enabled_strategies, build_strategy  # noqa: E402


def _best_f1_threshold(proba: np.ndarray, y: np.ndarray) -> float:
    """Threshold maximizing F1 on the given (in-sample) predictions."""
    if len(np.unique(y)) < 2:
        return 0.5
    grid = np.quantile(proba, np.linspace(0.05, 0.95, 19))
    best_t, best_f1 = 0.5, -1.0
    for t in grid:
        f1 = f1_score(y, (proba >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def train_strategy(db: Database, strat, sys_cfg: dict, mm_cfg: dict) -> None:
    sid = strat.strategy_id
    dcfg = sys_cfg["data"]
    tf = dcfg["timeframe"]
    exchange = dcfg["exchange"]

    signals = db.load_signals(sid)
    if signals.empty:
        print(f"\n[{sid}] no signals stored -- run scripts/backtest.py first."); return

    symbols = sorted(signals["symbol"].unique())
    ohlcv_map = db.load_ohlcv_map(symbols, tf, exchange=exchange)

    # 1. Labeling ------------------------------------------------------------
    cfg = BarrierConfig.from_configs(strat.labeling, mm_cfg.get("labeling", {}))
    labels = label_signals(signals, ohlcv_map, cfg)
    if labels.empty:
        print(f"\n[{sid}] no resolvable labels."); return
    db.upsert_labels(labels)

    # 2. Features ------------------------------------------------------------
    fb = FeatureBuilder()
    X = fb.build(signals, ohlcv_map, labels)
    if X.empty:
        print(f"\n[{sid}] no features built."); return

    lab = labels.set_index("signal_id")
    lab = lab.loc[lab.index.intersection(X.index)]
    X = X.loc[lab.index]
    y = lab["label"].to_numpy().astype(int)
    t0 = lab["entry_ts"].to_numpy()
    t1 = lab["label_end_ts"].to_numpy()
    ret = lab["realized_ret"].to_numpy()

    # Sample uniqueness weights (down-weight overlapping labels).
    lab_sym = lab.reset_index().merge(
        signals[["id", "symbol"]], left_on="signal_id", right_on="id", how="left")
    w = sample_weights(lab_sym, ohlcv_map).reindex(X.index).fillna(1.0).to_numpy()

    base_rate = y.mean()
    print(f"\n=== {sid} ===")
    print(f"  labeled samples : {len(y)}   base win-rate (PT-first): {base_rate:6.2%}")
    print(f"  features        : {X.shape[1]}   ({', '.join(list(X.columns)[:6])}, ...)")

    # 3. Purged + embargoed walk-forward CV ----------------------------------
    val = mm_cfg.get("validation", {})
    cv = PurgedWalkForwardCV.from_bars(
        n_splits=int(val.get("n_splits", 6)),
        embargo_bars=int(val.get("embargo_bars", 24)),
        bar_ms=timeframe_ms(tf),
    )
    model_params = mm_cfg.get("model", {}).get("params", {})
    calibration = mm_cfg.get("model", {}).get("calibration", "isotonic")

    optimize = mm_cfg.get("decision", {}).get("optimize_threshold", True)
    default_thr = float(mm_cfg.get("decision", {}).get("threshold", 0.5))

    oos_proba = np.full(len(y), np.nan)
    oos_take = np.full(len(y), np.nan)
    oos_thr = np.full(len(y), np.nan)
    n_folds = 0
    for train_idx, test_idx in cv.split(t0, t1):
        if len(np.unique(y[train_idx])) < 2:
            continue
        m = MetaModel(params=model_params, calibration=calibration)
        m.fit(X.iloc[train_idx], y[train_idx], sample_weight=w[train_idx])
        # Threshold is chosen on TRAIN predictions only -- the test fold never
        # informs the operating point (no optimistic bias in the reported P&L).
        thr = _best_f1_threshold(m.predict_proba(X.iloc[train_idx]), y[train_idx]) if optimize else default_thr
        p_test = m.predict_proba(X.iloc[test_idx])
        oos_proba[test_idx] = p_test
        oos_take[test_idx] = (p_test >= thr).astype(float)
        oos_thr[test_idx] = thr
        n_folds += 1

    mask = ~np.isnan(oos_proba)
    if mask.sum() < 20 or len(np.unique(y[mask])) < 2:
        print(f"  (insufficient OOS coverage: {int(mask.sum())} samples across {n_folds} folds)")
    else:
        yv, pv, rv = y[mask], oos_proba[mask], ret[mask]
        take = oos_take[mask].astype(bool)
        auc = roc_auc_score(yv, pv)
        signal_str = "weak/none" if auc < 0.55 else ("modest" if auc < 0.60 else "meaningful")
        print(f"  walk-forward OOS ({n_folds} folds, {int(mask.sum())} samples)")
        print(f"    AUC={auc:.3f} ({signal_str} discrimination)  "
              f"mean per-fold threshold={np.nanmean(oos_thr):.3f}")
        print(f"    precision={precision_score(yv, take, zero_division=0):.3f}  "
              f"recall={recall_score(yv, take, zero_division=0):.3f}  "
              f"f1={f1_score(yv, take, zero_division=0):.3f}")
        # P&L comparison: the whole point of the meta layer (threshold set on train).
        n_all, n_meta = len(rv), int(take.sum())
        pnl_all, pnl_meta = rv.sum(), rv[take].sum()
        avg_all = rv.mean()
        avg_meta = rv[take].mean() if n_meta else 0.0
        print(f"    take-ALL  : n={n_all:>6}  total={pnl_all:+8.2%}  avg/trade={avg_all:+.4%}")
        print(f"    take-META : n={n_meta:>6}  total={pnl_meta:+8.2%}  avg/trade={avg_meta:+.4%}  "
              f"(win-rate {yv[take].mean() if n_meta else 0:.2%})")
        print(f"    take-NONE : n=     0  total=  +0.00%")
        edge = (avg_meta - avg_all)
        verdict = "ADDS value" if (edge > 0 and auc >= 0.55) else (
            "marginal/within-noise" if edge > 0 else "no improvement")
        print(f"    >> meta edge vs take-all: {edge:+.4%} per trade ({verdict})")

    # 4. Final model on all data + register ----------------------------------
    final = MetaModel(params=model_params, calibration=calibration)
    final.fit(X, y, sample_weight=w)
    importance = final.feature_importance()
    shap_summary = final.shap_summary(X)
    metrics = {
        "n_samples": int(len(y)), "base_win_rate": float(base_rate),
        "n_folds": n_folds,
        "oos_auc": float(roc_auc_score(y[mask], oos_proba[mask])) if mask.sum() > 20 and len(np.unique(y[mask])) > 1 else None,
    }
    model_id, version, path = register_model(
        db, final, strategy_id=sid,
        train_start_ts=int(t0.min()), train_end_ts=int(t1.max()),
        metrics=metrics, feature_importance=importance, shap_summary=shap_summary,
    )
    print(f"  registered model id={model_id} version={version}")
    top = sorted(importance.items(), key=lambda kv: kv[1], reverse=True)[:8]
    print("  top features (gain): " + ", ".join(f"{k}={v:.0f}" for k, v in top))

    # Store OOS predictions for the dashboard (honest out-of-sample probabilities
    # with the per-fold train-selected decision + threshold).
    if mask.sum():
        pred_rows = [
            (int(sig_id), model_id, float(p), int(tk), float(th))
            for sig_id, p, tk, th in zip(
                X.index[mask], oos_proba[mask], oos_take[mask], oos_thr[mask])
        ]
        db.upsert_predictions(pred_rows)

    # Persist features (JSON) for reproducibility / dashboard.
    import json
    feats_json = {int(sid_): json.dumps({k: (None if pd.isna(v) else float(v))
                                         for k, v in row.items()})
                  for sid_, row in X.iterrows()}
    db.upsert_features(fb.version, feats_json)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train meta-labeling model(s)")
    ap.add_argument("--strategy", help="Single strategy id (default: all enabled)")
    args = ap.parse_args()

    sys_cfg = config.load_system_config()
    mm_cfg = config.load_meta_model_config()
    strategies = [build_strategy(args.strategy)] if args.strategy else build_enabled_strategies()

    with Database() as db:
        for strat in strategies:
            train_strategy(db, strat, sys_cfg, mm_cfg)


if __name__ == "__main__":
    main()
