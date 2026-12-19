"""Regularized walk-forward LightGBM gatekeeper with anti-overfit self-calibration."""
from typing import Any, Dict, List, Optional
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


class PooledWalkForwardGatekeeper:
    def __init__(self, prob_threshold: float = 0.54, min_samples: int = 80):
        self.requested_threshold = prob_threshold
        self.prob_threshold = prob_threshold
        self.min_samples = min_samples
        self.model: Optional[Any] = None
        self.is_trained = False

    @staticmethod
    def _label_setups(df: pd.DataFrame, max_hold_bars: int = 48) -> pd.DataFrame:
        """Causal triple-barrier labeling matching live execution (BE @ 0.55R, TP1 @ 0.95R)."""
        sig_indices = np.where(df["signal"].values != 0)[0]
        if len(sig_indices) == 0:
            return pd.DataFrame()

        highs = df["high"].values
        lows = df["low"].values
        signals = df["signal"].values
        entries = df["limit_entry"].values
        sls = df["stop_loss"].values
        n = len(df)

        rows: List[Dict[str, Any]] = []
        for idx in sig_indices:
            d = int(signals[idx])
            entry = float(entries[idx])
            sl = float(sls[idx])
            risk = abs(entry - sl)
            if risk <= 0 or np.isnan(entry) or np.isnan(sl):
                continue

            tp1 = entry + d * 0.95 * risk
            be = entry + d * 0.55 * risk
            filled = False
            be_active = False
            cur_sl = sl
            outcome = None

            end_bar = min(idx + max_hold_bars, n)
            for j in range(idx + 1, end_bar):
                if not filled:
                    if j - idx > 10:
                        break
                    if (d == 1 and lows[j] <= cur_sl) or (d == -1 and highs[j] >= cur_sl):
                        break
                    if (d == 1 and lows[j] <= entry) or (d == -1 and highs[j] >= entry):
                        filled = True
                    continue

                if not be_active and ((d == 1 and highs[j] >= be) or (d == -1 and lows[j] <= be)):
                    cur_sl = entry
                    be_active = True

                if (d == 1 and lows[j] <= cur_sl) or (d == -1 and highs[j] >= cur_sl):
                    outcome = 1 if be_active else 0
                    break

                if (d == 1 and highs[j] >= tp1) or (d == -1 and lows[j] <= tp1):
                    outcome = 1
                    break

            if outcome is not None:
                row_data = {col: float(df[col].iloc[idx]) for col in FEATURE_COLS if col in df.columns}
                row_data["timestamp"] = df.index[idx]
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

    def fit_on_basket(
        self,
        symbol_features: Dict[str, pd.DataFrame],
        symbol_markets: Dict[str, str],
    ) -> Dict[str, Any]:
        all_dfs: List[pd.DataFrame] = []
        for sym, feat_df in symbol_features.items():
            labeled = self._label_setups(feat_df)
            if not labeled.empty:
                labeled["market"] = symbol_markets.get(sym, "UNKNOWN")
                all_dfs.append(labeled)

        if not all_dfs:
            self.is_trained = False
            self.prob_threshold = 0.0
            return {"status": "insufficient_data", "samples": 0}

        dataset = pd.concat(all_dfs, ignore_index=True).sort_values("timestamp").reset_index(drop=True)
        n_samples = len(dataset)
        if n_samples < self.min_samples or dataset["target"].nunique() < 2:
            self.is_trained = False
            self.prob_threshold = 0.0
            return {"status": "insufficient_data", "samples": n_samples}

        X = dataset[FEATURE_COLS].fillna(0.0)
        y = dataset["target"].values

        n_splits = 5
        fold_size = n_samples // (n_splits + 1)
        oof_preds = np.full(n_samples, np.nan)

        for k in range(1, n_splits + 1):
            train_end = fold_size * k
            val_end = n_samples if k == n_splits else fold_size * (k + 1)
            if train_end < 40 or val_end <= train_end:
                continue
            y_train = y[:train_end]
            if len(np.unique(y_train)) < 2:
                continue
            clf = self._make_model()
            clf.fit(X.iloc[:train_end], y_train)
            oof_preds[train_end:val_end] = clf.predict_proba(X.iloc[train_end:val_end])[:, 1]

        valid_mask = ~np.isnan(oof_preds)
        oof_df = dataset.loc[valid_mask].copy()
        oof_df["prob"] = oof_preds[valid_mask]

        baseline_wr = float(oof_df["target"].mean() * 100.0) if not oof_df.empty else 0.0

        # Auto-select highest-win-rate threshold that keeps >= 35% of setups; fallback to 0.0 (Rules-Only) if AI doesn't beat baseline
        best_thresh = 0.0
        best_wr = baseline_wr
        for cand in [0.60, 0.58, 0.56, 0.54, 0.52, 0.50]:
            sub = oof_df[oof_df["prob"] >= cand]
            if len(sub) >= max(30, int(0.35 * len(oof_df))):
                cand_wr = float(sub["target"].mean() * 100.0)
                if cand_wr > best_wr + 0.5:
                    best_wr = cand_wr
                    best_thresh = cand
                    break

        self.prob_threshold = best_thresh
        approved_df = oof_df[oof_df["prob"] >= self.prob_threshold]
        filtered_wr = float(approved_df["target"].mean() * 100.0) if not approved_df.empty else baseline_wr

        by_market: Dict[str, Any] = {}
        for mkt, grp in oof_df.groupby("market"):
            m_app = grp[grp["prob"] >= self.prob_threshold]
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
            "status": "trained",
            "samples": int(n_samples),
            "active_threshold": round(self.prob_threshold, 2),
            "oof_total_setups": int(len(oof_df)),
            "oof_baseline_win_rate_pct": round(baseline_wr, 2),
            "oof_passed_gate": int(len(approved_df)),
            "oof_filtered_win_rate_pct": round(filtered_wr, 2),
            "oof_by_market": by_market,
        }

    def predict_probability(self, bar: pd.Series) -> float:
        if not self.is_trained or self.model is None:
            return 1.0
        row = pd.DataFrame([{col: float(bar.get(col, 0.0)) for col in FEATURE_COLS}]).fillna(0.0)
        return float(self.model.predict_proba(row)[0, 1])
