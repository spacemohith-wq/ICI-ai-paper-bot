"""Triple-Barrier labeling and Walk-Forward LightGBM probability gatekeeper."""
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import lightgbm as lgb


FEATURE_COLS: List[str] = [
    "atr_ratio",
    "ifvg_size_to_atr",
    "distance_to_200ema",
    "sweep_wick_to_body_ratio",
    "relative_volume_spike",
    "rsi_14",
    "smt_divergence_proxy",
    "pd_position",
]


def apply_triple_barrier_labels(
    df: pd.DataFrame,
    limit_expiry_bars: int = 8,
    vertical_barrier_bars: int = 32,
    tp1_rr: float = 1.2,
) -> pd.Series:
    """
    Triple-Barrier labeling:
      1   -> Limit filled within 8 bars AND TP1 (1:1.2 R:R) hit before SL/timeout.
      0   -> Limit filled AND SL hit (or vertical time barrier expired without TP1).
      NaN -> Limit never filled within 8 bars (excluded from classifier training).
    """
    labels = np.full(len(df), np.nan)
    signals = df["signal"].values
    entries = df["limit_entry"].values
    sls = df["stop_loss"].values
    highs = df["high"].values
    lows = df["low"].values

    for i in range(len(df)):
        sig = signals[i]
        if sig == 0:
            continue

        entry = entries[i]
        sl = sls[i]
        risk = abs(entry - sl)
        if np.isnan(risk) or risk <= 0:
            continue

        tp1 = entry + (tp1_rr * risk) if sig == 1 else entry - (tp1_rr * risk)

        fill_bar = None
        max_fill_idx = min(i + limit_expiry_bars, len(df) - 1)
        for j in range(i + 1, max_fill_idx + 1):
            if (sig == 1 and lows[j] <= sl) or (sig == -1 and highs[j] >= sl):
                break
            if (sig == 1 and lows[j] <= entry) or (sig == -1 and highs[j] >= entry):
                fill_bar = j
                break

        if fill_bar is None:
            continue

        if fill_bar + vertical_barrier_bars >= len(df):
            end_idx = len(df) - 1
            resolved = False
            outcome = np.nan
            for k in range(fill_bar, end_idx + 1):
                if sig == 1:
                    if lows[k] <= sl:
                        outcome, resolved = 0, True
                        break
                    if highs[k] >= tp1:
                        outcome, resolved = 1, True
                        break
                else:
                    if highs[k] >= sl:
                        outcome, resolved = 0, True
                        break
                    if lows[k] <= tp1:
                        outcome, resolved = 1, True
                        break
            if resolved:
                labels[i] = outcome
            continue

        end_idx = fill_bar + vertical_barrier_bars
        outcome = 0
        for k in range(fill_bar, end_idx + 1):
            if sig == 1:
                if lows[k] <= sl:
                    outcome = 0
                    break
                if highs[k] >= tp1:
                    outcome = 1
                    break
            else:
                if highs[k] >= sl:
                    outcome = 0
                    break
                if lows[k] <= tp1:
                    outcome = 1
                    break
        labels[i] = outcome

    return pd.Series(labels, index=df.index, name="target")


class PooledWalkForwardGatekeeper:
    """
    Trains LightGBM on a chronological pooled global basket using anchored
    walk-forward splits with a time-based purge gap to prevent label leakage.
    """

    def __init__(
        self,
        prob_threshold: float = 0.68,
        n_splits: int = 5,
        purge_days: int = 10,
    ):
        self.prob_threshold = prob_threshold
        self.n_splits = n_splits
        self.purge_days = purge_days
        self.live_model: Optional[lgb.LGBMClassifier] = None
        self.training_samples: int = 0

    def _build_classifier(self) -> lgb.LGBMClassifier:
        return lgb.LGBMClassifier(
            objective="binary",
            n_estimators=150,
            learning_rate=0.03,
            num_leaves=15,
            max_depth=4,
            min_child_samples=12,
            colsample_bytree=0.8,
            subsample=0.8,
            reg_alpha=1.0,
            reg_lambda=2.0,
            random_state=42,
            verbose=-1,
        )

    def fit_on_basket(
        self, symbol_dfs: Dict[str, pd.DataFrame], symbol_markets: Dict[str, str]
    ) -> Dict[str, Any]:
        labeled_frames = []
        for sym, df in symbol_dfs.items():
            tmp = df.copy()
            tmp["target"] = apply_triple_barrier_labels(tmp)
            tmp["symbol"] = sym
            tmp["market"] = symbol_markets.get(sym, "OTHER")
            valid = tmp[(tmp["signal"] != 0) & (tmp["target"].notna())].copy()
            if not valid.empty:
                labeled_frames.append(valid)

        if not labeled_frames:
            return {"status": "insufficient_data", "samples": 0}

        pooled = pd.concat(labeled_frames).sort_index()
        self.training_samples = len(pooled)

        if len(pooled) < 30 or pooled["target"].nunique() < 2:
            return {"status": "insufficient_data", "samples": len(pooled)}

        oof_rows = []
        fold_size = len(pooled) // (self.n_splits + 1)

        for fold in range(1, self.n_splits + 1):
            test_start_pos = fold * fold_size
            test_end_pos = (fold + 1) * fold_size if fold < self.n_splits else len(pooled)
            test_slice = pooled.iloc[test_start_pos:test_end_pos]
            if test_slice.empty:
                continue

            cutoff_time = test_slice.index[0] - pd.Timedelta(days=self.purge_days)
            train_slice = pooled[pooled.index < cutoff_time]

            if len(train_slice) < 20 or train_slice["target"].nunique() < 2:
                continue

            clf = self._build_classifier()
            clf.fit(train_slice[FEATURE_COLS], train_slice["target"].astype(int))
            probs = clf.predict_proba(test_slice[FEATURE_COLS])[:, 1]

            for mkt, prob, actual in zip(
                test_slice["market"].tolist(),
                probs.tolist(),
                test_slice["target"].astype(int).tolist(),
            ):
                oof_rows.append({"market": mkt, "prob": prob, "actual": actual})

        latest_ts = pooled.index[-1]
        final_train = pooled[pooled.index <= (latest_ts - pd.Timedelta(days=self.purge_days))]
        if len(final_train) < 20 or final_train["target"].nunique() < 2:
            final_train = pooled

        self.live_model = self._build_classifier()
        self.live_model.fit(final_train[FEATURE_COLS], final_train["target"].astype(int))

        metrics: Dict[str, Any] = {
            "status": "trained",
            "samples": int(len(pooled)),
            "raw_historical_win_rate_pct": round(float(pooled["target"].mean()) * 100.0, 2),
        }

        if oof_rows:
            oof_df = pd.DataFrame(oof_rows)
            passed = oof_df[oof_df["prob"] >= self.prob_threshold]
            metrics["oof_total_setups"] = int(len(oof_df))
            metrics["oof_baseline_win_rate_pct"] = round(float(oof_df["actual"].mean()) * 100.0, 2)
            metrics["oof_passed_gate"] = int(len(passed))
            if not passed.empty:
                metrics["oof_filtered_win_rate_pct"] = round(float(passed["actual"].mean()) * 100.0, 2)

            by_market = {}
            for mkt, grp in oof_df.groupby("market"):
                p_grp = grp[grp["prob"] >= self.prob_threshold]
                by_market[str(mkt)] = {
                    "oof_setups": int(len(grp)),
                    "baseline_wr_pct": round(float(grp["actual"].mean()) * 100.0, 2),
                    "ai_approved": int(len(p_grp)),
                    "ai_wr_pct": round(float(p_grp["actual"].mean()) * 100.0, 2) if not p_grp.empty else None,
                }
            metrics["oof_by_market"] = by_market

        return metrics

    def predict_probability(self, feature_row: pd.Series) -> float:
        if self.live_model is None:
            return 0.0
        X = pd.DataFrame([feature_row[FEATURE_COLS]])
        return float(self.live_model.predict_proba(X)[0, 1])
