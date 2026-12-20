"""Regularized walk-forward LightGBM gatekeeper aligned with exact trade outcomes & purged validation.

Part-2 Audit Fixes Applied:
  - Item 1: `_label_setups` simulates the EXACT live/backtest trade mechanics:
            strict trade-through limit fill, stop-first evaluation, breakeven ONLY after TP1 (0.95R),
            real TP2 distance crediting, 42-bar TIME_EXIT (no dropped timeouts), 0.25x per-position cap (1.0x portfolio),
            and market-aware slippage/fees. No more false 0.55R win labels.
  - Item 3: Explicit `gate_active` / `gate_status` ("ACTIVE" vs "GATE_OFF") reporting. Untrained models
            return neutral 0.50 (never 1.0), and pass-through calibrations never impersonate "AI approved".
  - Item 6: Time-based purge + 48h embargo (`exit_time <= fold_start - 48h`) and nested chronological
            inner-validation threshold calibration (never tuning on the reported OOF test folds).
"""
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier
    HAS_LGB = False


FEATURE_COLS = [
    "pd_position",
    "rsi_14",
    "atr_ratio",
    "ifvg_size_to_atr",
    "distance_to_200ema",
    "sweep_wick_to_body_ratio",
    "relative_volume_spike",
    "smt_divergence_proxy",
]

MARKET_COSTS: Dict[str, Tuple[float, float, float]] = {
    "INDIA": (1.5, 2.0, 20.0),
    "US": (1.0, 0.5, 0.0),
    "CRYPTO": (2.0, 4.0, 0.0),
    "FOREX": (1.0, 1.0, 0.0),
    "METALS": (1.5, 1.5, 0.0),
}


class PooledWalkForwardGatekeeper:
    def __init__(
        self,
        prob_threshold: float = 0.54,
        min_samples: int = 80,
        embargo_hours: int = 48,
    ):
        self.requested_threshold = prob_threshold
        self.prob_threshold = 0.0
        self.min_samples = min_samples
        self.embargo_hours = int(embargo_hours)
        self.model: Optional[Any] = None
        self.is_trained = False
        self.gate_active = False
        self.gate_status = "GATE_OFF"
        self.gate_reason = "untrained"

    def is_gate_active(self) -> bool:
        return bool(self.is_trained and self.gate_active and self.prob_threshold > 0.0)

    @staticmethod
    def _label_setups(
        df: pd.DataFrame,
        market: str = "US",
        max_hold_bars: int = 42,
        limit_wait_bars: int = 10,
        rr_tp1: float = 0.95,
        tp1_frac: float = 0.75,
        risk_inr: float = 750.0,
        capital_inr: float = 100000.0,
    ) -> pd.DataFrame:
        """Causal trade-outcome labeling matching live & backtest execution identically."""
        if df is None or df.empty or "signal" not in df.columns:
            return pd.DataFrame()

        sig_indices = np.where(df["signal"].values != 0)[0]
        if len(sig_indices) == 0:
            return pd.DataFrame()

        highs = df["high"].to_numpy(dtype=float)
        lows = df["low"].to_numpy(dtype=float)
        closes = df["close"].to_numpy(dtype=float)
        signals = df["signal"].to_numpy(dtype=int)
        entries = df["limit_entry"].to_numpy(dtype=float)
        sls = df["stop_loss"].to_numpy(dtype=float)
        tps = df["tp2_target"].to_numpy(dtype=float) if "tp2_target" in df.columns else np.full(len(df), np.nan)
        n = len(df)

        slip_bps, fee_bps, fixed_fee_inr = MARKET_COSTS.get(market, (1.5, 1.5, 0.0))
        leg_bps = (slip_bps + fee_bps) / 10_000.0

        rows: List[Dict[str, Any]] = []
        for idx in sig_indices:
            if idx >= n - 2:
                continue
            d = int(signals[idx])
            entry = float(entries[idx])
            init_sl = float(sls[idx])
            risk = abs(entry - init_sl)
            if not np.isfinite(entry) or not np.isfinite(init_sl) or risk <= 0 or entry <= 0:
                continue

            tp2_px = float(tps[idx])
            if not np.isfinite(tp2_px):
                tp2_px = entry + d * 2.5 * risk

            fill_i = -1
            for w in range(idx + 1, min(idx + limit_wait_bars + 1, n - 1)):
                if (d == 1 and lows[w] <= init_sl) or (d == -1 and highs[w] >= init_sl):
                    break
                if (d == 1 and lows[w] < entry) or (d == -1 and highs[w] > entry):
                    fill_i = w
                    break
            if fill_i < 0:
                continue

            max_pos_notional = capital_inr * 0.25
            raw_qty = risk_inr / risk
            raw_notional = entry * raw_qty
            qty = (max_pos_notional / entry) if raw_notional > max_pos_notional else raw_qty
            if qty <= 0:
                continue

            roundtrip_fee_inr = (entry * qty * leg_bps + fixed_fee_inr) * 2.0
            tp1_px = entry + d * rr_tp1 * risk
            tp1_qty = qty * tp1_frac
            rem_qty = qty
            cur_sl = init_sl
            tp1_hit = False
            realized_gross_inr = 0.0
            exit_i = min(fill_i + max_hold_bars, n - 1)
            reason = "TIME_EXIT"

            for j in range(fill_i + 1, min(fill_i + max_hold_bars + 1, n)):
                hi, lo = highs[j], lows[j]
                if (d == 1 and lo <= cur_sl) or (d == -1 and hi >= cur_sl):
                    realized_gross_inr += d * (cur_sl - entry) * rem_qty
                    reason = "TP1_BE_EXIT" if tp1_hit else "STOP_LOSS"
                    exit_i = j
                    break
                if not tp1_hit and ((d == 1 and hi >= tp1_px) or (d == -1 and lo <= tp1_px)):
                    realized_gross_inr += d * (tp1_px - entry) * tp1_qty
                    rem_qty -= tp1_qty
                    tp1_hit = True
                    cur_sl = entry
                if tp1_hit and ((d == 1 and hi >= tp2_px) or (d == -1 and lo <= tp2_px)):
                    realized_gross_inr += d * (tp2_px - entry) * rem_qty
                    reason = "TP2_RUNNER"
                    exit_i = j
                    break
            else:
                realized_gross_inr += d * (closes[exit_i] - entry) * rem_qty

            total_fee_inr = roundtrip_fee_inr + (fixed_fee_inr if tp1_hit and fixed_fee_inr > 0 else 0.0)
            net_r = (realized_gross_inr - total_fee_inr) / max(risk_inr, 1.0)
            outcome = 1 if net_r > 0.0 else 0

            row_data = {col: float(df[col].iloc[idx]) if col in df.columns else 0.0 for col in FEATURE_COLS}
            row_data["timestamp"] = df.index[idx]
            row_data["entry_time"] = df.index[fill_i]
            row_data["exit_time"] = df.index[exit_i]
            row_data["r_mult"] = round(float(net_r), 4)
            row_data["reason"] = reason
            row_data["target"] = outcome
            rows.append(row_data)

        return pd.DataFrame(rows)

    @staticmethod
    def _make_model() -> Any:
        if HAS_LGB:
            return lgb.LGBMClassifier(
                n_estimators=70,
                learning_rate=0.03,
                max_depth=2,
                num_leaves=4,
                min_child_samples=35,
                subsample=0.75,
                subsample_freq=1,
                colsample_bytree=0.75,
                reg_alpha=3.0,
                reg_lambda=8.0,
                random_state=42,
                verbose=-1,
            )
        return GradientBoostingClassifier(
            n_estimators=60,
            learning_rate=0.03,
            max_depth=2,
            min_samples_leaf=30,
            subsample=0.75,
            random_state=42,
        )

    @staticmethod
    def _calibrate_threshold_on_slice(
        probs: np.ndarray, targets: np.ndarray, rs: np.ndarray
    ) -> Tuple[float, bool]:
        mask = np.isfinite(probs)
        n_valid = int(mask.sum())
        if n_valid < 20:
            return 0.0, False

        p = probs[mask]
        y = targets[mask]
        r = rs[mask]
        base_wr = float(y.mean() * 100.0)
        base_exp = float(r.mean())
        min_keep = max(12, int(0.35 * n_valid))

        best_thr = 0.0
        best_exp = base_exp
        for cand in (0.60, 0.58, 0.56, 0.54, 0.52, 0.50):
            sel = p >= cand
            if int(sel.sum()) < min_keep:
                continue
            cand_wr = float(y[sel].mean() * 100.0)
            cand_exp = float(r[sel].mean())
            if cand_wr > base_wr + 0.5 and cand_exp > best_exp:
                best_exp = cand_exp
                best_thr = cand

        return (best_thr, True) if best_thr > 0.0 else (0.0, False)

    def fit_on_basket(
        self,
        symbol_features: Dict[str, pd.DataFrame],
        symbol_markets: Dict[str, str],
    ) -> Dict[str, Any]:
        all_dfs: List[pd.DataFrame] = []
        for sym, feat_df in symbol_features.items():
            mkt = symbol_markets.get(sym, "US")
            labeled = self._label_setups(feat_df, market=mkt)
            if not labeled.empty:
                labeled["market"] = mkt
                all_dfs.append(labeled)

        if not all_dfs:
            self.is_trained = False
            self.gate_active = False
            self.prob_threshold = 0.0
            self.gate_status = "GATE_OFF"
            self.gate_reason = "insufficient_data"
            return {
                "status": "insufficient_data",
                "gate_active": False,
                "gate_status": "GATE_OFF",
                "gate_reason": "insufficient_data",
                "samples": 0,
            }

        dataset = pd.concat(all_dfs, ignore_index=True).sort_values("entry_time").reset_index(drop=True)
        n_samples = len(dataset)
        if n_samples < self.min_samples or dataset["target"].nunique() < 2:
            self.is_trained = False
            self.gate_active = False
            self.prob_threshold = 0.0
            self.gate_status = "GATE_OFF"
            self.gate_reason = "insufficient_data"
            return {
                "status": "insufficient_data",
                "gate_active": False,
                "gate_status": "GATE_OFF",
                "gate_reason": "insufficient_data",
                "samples": int(n_samples),
            }

        X = dataset[FEATURE_COLS].fillna(0.0)
        y = dataset["target"].to_numpy(dtype=int)
        rs = dataset["r_mult"].to_numpy(dtype=float)
        entry_ts = pd.to_datetime(dataset["entry_time"], utc=True)
        exit_ts = pd.to_datetime(dataset["exit_time"], utc=True)
        embargo = pd.Timedelta(hours=self.embargo_hours)

        n_splits = 5
        fold_size = n_samples // (n_splits + 1)
        oof_preds = np.full(n_samples, np.nan, dtype=float)
        oof_approved_mask = np.zeros(n_samples, dtype=bool)
        oof_gate_was_on = np.zeros(n_samples, dtype=bool)

        for k in range(1, n_splits + 1):
            val_start = fold_size * k
            val_end = n_samples if k == n_splits else fold_size * (k + 1)
            if val_start < 40 or val_end <= val_start:
                continue

            fold_start_ts = entry_ts.iloc[val_start]
            purge_cutoff = fold_start_ts - embargo
            train_mask = (np.arange(n_samples) < val_start) & (exit_ts <= purge_cutoff).to_numpy()
            train_idx = np.where(train_mask)[0]
            if len(train_idx) < 40 or len(np.unique(y[train_idx])) < 2:
                continue

            inner_split = int(len(train_idx) * 0.75)
            inner_val_idx = train_idx[inner_split:]
            fold_thr, fold_active = 0.0, False
            if len(inner_val_idx) >= 20:
                inner_val_start_ts = entry_ts.iloc[inner_val_idx[0]]
                inner_cutoff = inner_val_start_ts - embargo
                inner_tr_idx = [i for i in train_idx[:inner_split] if exit_ts.iloc[i] <= inner_cutoff]
                if len(inner_tr_idx) >= 30 and len(np.unique(y[inner_tr_idx])) >= 2:
                    inner_clf = self._make_model()
                    inner_clf.fit(X.iloc[inner_tr_idx], y[inner_tr_idx])
                    ival_probs = inner_clf.predict_proba(X.iloc[inner_val_idx])[:, 1]
                    fold_thr, fold_active = self._calibrate_threshold_on_slice(
                        ival_probs, y[inner_val_idx], rs[inner_val_idx]
                    )

            clf = self._make_model()
            clf.fit(X.iloc[train_idx], y[train_idx])
            val_probs = clf.predict_proba(X.iloc[val_start:val_end])[:, 1]
            oof_preds[val_start:val_end] = val_probs
            oof_gate_was_on[val_start:val_end] = fold_active
            oof_approved_mask[val_start:val_end] = (val_probs >= fold_thr) if fold_active else True

        valid_mask = np.isfinite(oof_preds)
        oof_df = dataset.loc[valid_mask].copy()
        oof_df["prob"] = oof_preds[valid_mask]
        oof_df["approved"] = oof_approved_mask[valid_mask]
        oof_df["gate_on"] = oof_gate_was_on[valid_mask]

        baseline_wr = float(oof_df["target"].mean() * 100.0) if not oof_df.empty else 0.0
        baseline_exp = float(oof_df["r_mult"].mean()) if not oof_df.empty else 0.0

        cal_start = max(40, int(n_samples * 0.80))
        live_thr, live_active = 0.0, False
        if n_samples - cal_start >= 20:
            cal_cutoff = entry_ts.iloc[cal_start] - embargo
            cal_tr_idx = np.where((np.arange(n_samples) < cal_start) & (exit_ts <= cal_cutoff).to_numpy())[0]
            if len(cal_tr_idx) >= 40 and len(np.unique(y[cal_tr_idx])) >= 2:
                cal_clf = self._make_model()
                cal_clf.fit(X.iloc[cal_tr_idx], y[cal_tr_idx])
                cal_probs = cal_clf.predict_proba(X.iloc[cal_start:])[:, 1]
                live_thr, live_active = self._calibrate_threshold_on_slice(
                    cal_probs, y[cal_start:], rs[cal_start:]
                )

        self.prob_threshold = float(live_thr) if live_active else 0.0
        self.gate_active = bool(live_active)
        self.gate_status = "ACTIVE" if live_active else "GATE_OFF"
        self.gate_reason = "calibrated_lift" if live_active else "no_calibration_lift_passthrough"

        approved_df = oof_df[oof_df["approved"]] if not oof_df.empty else oof_df
        filtered_wr = float(approved_df["target"].mean() * 100.0) if not approved_df.empty else baseline_wr
        filtered_exp = float(approved_df["r_mult"].mean()) if not approved_df.empty else baseline_exp

        by_market: Dict[str, Any] = {}
        for mkt, grp in oof_df.groupby("market"):
            m_app = grp[grp["approved"]]
            by_market[str(mkt)] = {
                "oof_setups": int(len(grp)),
                "baseline_wr_pct": round(float(grp["target"].mean() * 100.0), 2),
                "ai_approved": int(len(m_app)),
                "ai_wr_pct": round(float(m_app["target"].mean() * 100.0), 2) if len(m_app) > 0 else None,
            }

        self.model = self._make_model()
        self.model.fit(X, y)
        self.is_trained = True

        return {
            "status": "trained" if live_active else "gate_off",
            "gate_active": bool(live_active),
            "gate_status": self.gate_status,
            "gate_reason": self.gate_reason,
            "samples": int(n_samples),
            "active_threshold": round(self.prob_threshold, 2),
            "purge_embargo_hours": int(self.embargo_hours),
            "threshold_method": "nested_chronological_val",
            "oof_total_setups": int(len(oof_df)),
            "oof_baseline_win_rate_pct": round(baseline_wr, 2),
            "oof_baseline_expectancy_r": round(baseline_exp, 3),
            "oof_passed_gate": int(len(approved_df)) if live_active else 0,
            "oof_filtered_win_rate_pct": round(filtered_wr, 2),
            "oof_filtered_expectancy_r": round(filtered_exp, 3),
            "oof_by_market": by_market,
        }

    def predict_probability(self, bar: pd.Series) -> float:
        """Returns predicted win probability, or neutral 0.50 when untrained (never 1.0)."""
        if not self.is_trained or self.model is None:
            return 0.50
        row = pd.DataFrame([{col: float(bar.get(col, 0.0)) for col in FEATURE_COLS}]).fillna(0.0)
        return float(self.model.predict_proba(row)[0, 1])
