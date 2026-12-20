"""Causal 1H ICT/SMC signal detection with active Dual-HTF (Daily + 4H) bias and bounded TP2 >= 2.5R.

Part-2 Audit Fixes Applied:
  - Item 2: Wired the 4H 50 EMA filter (`mtf_bull` / `mtf_bear`) into `htf_bullish` / `htf_bearish`
            (strictly causal via `.shift(1)` so partial 4H bars are never read) and aligned all comments
            with actual parameter values (0.65x ATR, 0.82/0.18 PD bounds, >= 4 bars fractal age).
  - Item 4: Enforced TP2 strictly above TP1 and within [min_tp2_r, max_tp2_r] (default [2.5R, 6.0R])
            so external fractal targets never collapse below TP1 (e.g. 0.44R) or explode to 87R.
"""
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
import pandas as pd


@dataclass
class StrategyConfig:
    htf_ema_period: int = 200            # Daily 200 EMA macro trend filter
    mtf_ema_period: int = 50             # 4H 50 EMA intermediate trend filter
    use_mtf_filter: bool = True          # Apply completed 4H 50 EMA filter alongside Daily 200 EMA
    pd_swing_lookback: int = 30          # 30 Daily bars (~6 weeks swing range)
    pd_bull_max: float = 0.82            # Avoid longing above 82% of 30D range
    pd_bear_min: float = 0.18            # Avoid shorting below 18% of 30D range
    fractal_period: int = 2              # 2 left, 2 right -> confirmed causally at t+2
    min_fractal_age: int = 4             # Fractal must be >= 4 1H bars old before sweep
    ifvg_window: int = 6                 # Max 1H bars post-sweep for displacement confirmation
    atr_period: int = 14
    displacement_atr_mult: float = 0.65  # Body > 0.65x 1H ATR confirms institutional displacement
    min_sweep_wick_ratio: float = 0.12   # Reject weak micro-pokes; require genuine stop-hunt wick
    min_tp2_r: float = 2.5               # Guarantee TP2 >= 2.5R (strictly above TP1 = 0.95R)
    max_tp2_r: float = 6.0               # Cap distant external fractal outliers at 6.0R
    killzone_tz: str = "UTC"
    killzone_start: str = "00:00"        # Swing window default; overridden per market in paper_runner.py
    killzone_end: str = "23:59"
    risk_per_trade: float = 0.0075       # 0.75% equity risk per trade


class CausalICTEngine:
    def __init__(self, config: StrategyConfig = StrategyConfig()):
        self.cfg = config

    @staticmethod
    def _normalize_utc_index(df: pd.DataFrame) -> pd.DataFrame:
        """Ensures a sorted UTC DatetimeIndex with uniform nanosecond resolution."""
        out = df.copy().sort_index()
        idx = pd.to_datetime(out.index, utc=True)
        if hasattr(idx, "as_unit"):
            idx = idx.as_unit("ns")
        out.index = idx
        return out

    @staticmethod
    def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
        high_low = df["high"] - df["low"]
        high_close = (df["high"] - df["close"].shift(1)).abs()
        low_close = (df["low"] - df["close"].shift(1)).abs()
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        return tr.ewm(alpha=1.0 / period, adjust=False).mean()

    @staticmethod
    def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
        delta = series.diff()
        gain = delta.clip(lower=0).ewm(alpha=1.0 / period, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1.0 / period, adjust=False).mean()
        rs = gain / loss.replace(0, np.nan)
        return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    def add_htf_bias_and_pd_arrays(
        self, ltf_df: pd.DataFrame, htf_df: pd.DataFrame, mtf_df: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """Merges Daily 200 EMA, completed 4H 50 EMA, and Premium/Discount zones causally.

        Higher-timeframe bars are shifted by 1 closed bar so 1H candles never see unclosed/partial HTF bars.
        """
        htf = self._normalize_utc_index(htf_df)
        htf["htf_ema200"] = htf["close"].ewm(span=self.cfg.htf_ema_period, adjust=False).mean()
        htf["htf_swing_high"] = htf["high"].rolling(self.cfg.pd_swing_lookback).max()
        htf["htf_swing_low"] = htf["low"].rolling(self.cfg.pd_swing_lookback).min()

        htf_closed = htf[["htf_ema200", "htf_swing_high", "htf_swing_low"]].shift(1).dropna()
        ltf_sorted = self._normalize_utc_index(ltf_df)

        merged = pd.merge_asof(
            ltf_sorted,
            htf_closed,
            left_index=True,
            right_index=True,
            direction="backward",
        )

        if self.cfg.use_mtf_filter and mtf_df is not None and not mtf_df.empty:
            mtf = self._normalize_utc_index(mtf_df)
            mtf["mtf_ema50"] = mtf["close"].ewm(span=self.cfg.mtf_ema_period, adjust=False).mean()
            mtf_closed = mtf[["mtf_ema50"]].shift(1).dropna()
            merged = pd.merge_asof(
                merged,
                mtf_closed,
                left_index=True,
                right_index=True,
                direction="backward",
            )
            mtf_bull = merged["close"] > merged["mtf_ema50"]
            mtf_bear = merged["close"] < merged["mtf_ema50"]
        else:
            merged["mtf_ema50"] = merged["htf_ema200"]
            mtf_bull = pd.Series(True, index=merged.index)
            mtf_bear = pd.Series(True, index=merged.index)

        rng = (merged["htf_swing_high"] - merged["htf_swing_low"]).replace(0, np.nan)
        merged["pd_position"] = ((merged["close"] - merged["htf_swing_low"]) / rng).fillna(0.5)

        # Dual-HTF Bullish: Daily > 200 EMA, completed 4H > 50 EMA (when enabled), and PD < 0.82
        merged["htf_bullish"] = (
            (merged["close"] > merged["htf_ema200"])
            & mtf_bull.fillna(False)
            & (merged["pd_position"] < self.cfg.pd_bull_max)
        )
        # Dual-HTF Bearish: Daily < 200 EMA, completed 4H < 50 EMA (when enabled), and PD > 0.18
        merged["htf_bearish"] = (
            (merged["close"] < merged["htf_ema200"])
            & mtf_bear.fillna(False)
            & (merged["pd_position"] > self.cfg.pd_bear_min)
        )
        return merged

    def detect_causal_fractals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Williams Fractal (n=2): pivot at t-2 is confirmed strictly at bar t."""
        n = self.cfg.fractal_period
        window = 2 * n + 1

        roll_max = df["high"].rolling(window=window).max()
        roll_min = df["low"].rolling(window=window).min()

        pivot_high = df["high"].shift(n)
        pivot_low = df["low"].shift(n)

        df["fractal_high_confirmed"] = np.where(pivot_high == roll_max, pivot_high, np.nan)
        df["fractal_low_confirmed"] = np.where(pivot_low == roll_min, pivot_low, np.nan)
        return df

    def detect_fvgs(self, df: pd.DataFrame) -> pd.DataFrame:
        """3-candle Fair Value Gap confirmed causally at bar t."""
        df["bull_fvg_top"] = np.where(df["low"] > df["high"].shift(2), df["low"], np.nan)
        df["bull_fvg_bot"] = np.where(df["low"] > df["high"].shift(2), df["high"].shift(2), np.nan)

        df["bear_fvg_top"] = np.where(df["high"] < df["low"].shift(2), df["low"].shift(2), np.nan)
        df["bear_fvg_bot"] = np.where(df["high"] < df["low"].shift(2), df["high"], np.nan)
        return df

    def generate_signals_and_features(
        self,
        ltf_df: pd.DataFrame,
        htf_df: pd.DataFrame,
        corr_df: Optional[pd.DataFrame] = None,
        mtf_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        df = self._normalize_utc_index(ltf_df)
        df["atr_14"] = self.compute_atr(df, self.cfg.atr_period)
        df["atr_50"] = self.compute_atr(df, 50)
        df["rsi_14"] = self.compute_rsi(df["close"], 14)
        df["vol_sma_20"] = df["volume"].rolling(20).mean()

        df = self.add_htf_bias_and_pd_arrays(df, htf_df, mtf_df=mtf_df)
        df = self.detect_causal_fractals(df)
        df = self.detect_fvgs(df)

        if corr_df is not None and not corr_df.empty:
            corr_norm = self._normalize_utc_index(corr_df)
            corr_aligned = corr_norm["close"].reindex(df.index, method="ffill")
            df["smt_divergence_proxy"] = (
                df["close"].pct_change(5) - corr_aligned.pct_change(5)
            ).fillna(0.0)
        else:
            df["smt_divergence_proxy"] = 0.0

        if df.index.tz is not None:
            local_times = df.index.tz_convert(self.cfg.killzone_tz).strftime("%H:%M")
        else:
            local_times = df.index.strftime("%H:%M")
        in_killzone = (local_times >= self.cfg.killzone_start) & (
            local_times <= self.cfg.killzone_end
        )

        n_rows = len(df)
        signals = np.zeros(n_rows, dtype=int)
        entry_prices = np.full(n_rows, np.nan)
        stop_losses = np.full(n_rows, np.nan)
        tp2_targets = np.full(n_rows, np.nan)
        ifvg_sizes = np.full(n_rows, np.nan)
        sweep_wick_ratios = np.full(n_rows, np.nan)

        active_fractal_lows: list[Tuple[int, float]] = []
        active_fractal_highs: list[Tuple[int, float]] = []

        pending_bull_sweep = None
        pending_bear_sweep = None
        last_bear_fvg = None
        last_bull_fvg = None

        highs = df["high"].values
        lows = df["low"].values
        opens = df["open"].values
        closes = df["close"].values
        atrs = df["atr_14"].values
        rsis = df["rsi_14"].values
        f_highs = df["fractal_high_confirmed"].values
        f_lows = df["fractal_low_confirmed"].values
        bull_bias = df["htf_bullish"].fillna(False).values
        bear_bias = df["htf_bearish"].fillna(False).values
        bear_fvg_top = df["bear_fvg_top"].values
        bear_fvg_bot = df["bear_fvg_bot"].values
        bull_fvg_top = df["bull_fvg_top"].values
        bull_fvg_bot = df["bull_fvg_bot"].values

        min_tp2_r = max(float(self.cfg.min_tp2_r), 1.5)
        max_tp2_r = max(float(self.cfg.max_tp2_r), min_tp2_r)
        start_idx = min(60, max(5, n_rows - 1))

        for i in range(start_idx, n_rows):
            if not np.isnan(f_lows[i]):
                active_fractal_lows.append((i - self.cfg.fractal_period, float(f_lows[i])))
            if not np.isnan(f_highs[i]):
                active_fractal_highs.append((i - self.cfg.fractal_period, float(f_highs[i])))

            active_fractal_lows = [(idx, lvl) for idx, lvl in active_fractal_lows if i - idx <= 160]
            active_fractal_highs = [(idx, lvl) for idx, lvl in active_fractal_highs if i - idx <= 160]

            if not np.isnan(bear_fvg_top[i]):
                last_bear_fvg = (i, float(bear_fvg_top[i]), float(bear_fvg_bot[i]))
            if not np.isnan(bull_fvg_top[i]):
                last_bull_fvg = (i, float(bull_fvg_top[i]), float(bull_fvg_bot[i]))

            body = abs(closes[i] - opens[i])
            body_safe = max(body, 1e-8)

            swept_lows = [
                lvl
                for idx, lvl in active_fractal_lows
                if (i - idx) >= self.cfg.min_fractal_age
                and min(lows[i], lows[i - 1]) < lvl
                and closes[i] > lvl
            ]
            if swept_lows:
                target_low = max(swept_lows)
                sweep_extreme = float(min(lows[i], lows[i - 1]))
                wick_ratio = float((target_low - sweep_extreme) / body_safe)
                if wick_ratio >= self.cfg.min_sweep_wick_ratio:
                    pending_bull_sweep = {
                        "sweep_bar": i,
                        "sweep_wick": sweep_extreme,
                        "wick_ratio": wick_ratio,
                        "opposing_fvg": last_bear_fvg,
                    }
                    active_fractal_lows = [(idx, lvl) for idx, lvl in active_fractal_lows if lvl < sweep_extreme]

            swept_highs = [
                lvl
                for idx, lvl in active_fractal_highs
                if (i - idx) >= self.cfg.min_fractal_age
                and max(highs[i], highs[i - 1]) > lvl
                and closes[i] < lvl
            ]
            if swept_highs:
                target_high = min(swept_highs)
                sweep_extreme = float(max(highs[i], highs[i - 1]))
                wick_ratio = float((sweep_extreme - target_high) / body_safe)
                if wick_ratio >= self.cfg.min_sweep_wick_ratio:
                    pending_bear_sweep = {
                        "sweep_bar": i,
                        "sweep_wick": sweep_extreme,
                        "wick_ratio": wick_ratio,
                        "opposing_fvg": last_bull_fvg,
                    }
                    active_fractal_highs = [(idx, lvl) for idx, lvl in active_fractal_highs if lvl > sweep_extreme]

            is_displacement = (not np.isnan(atrs[i])) and (body > self.cfg.displacement_atr_mult * atrs[i])

            if pending_bull_sweep is not None:
                bars_since = i - pending_bull_sweep["sweep_bar"]
                if bars_since > self.cfg.ifvg_window:
                    pending_bull_sweep = None
                elif (
                    is_displacement
                    and closes[i] > opens[i]
                    and bull_bias[i]
                    and in_killzone[i]
                    and 36.0 <= rsis[i] <= 70.0
                ):
                    sl = pending_bull_sweep["sweep_wick"] - (0.45 * atrs[i])
                    fvg = pending_bull_sweep["opposing_fvg"]
                    proximal_edge = np.nan
                    gap_size = body * 0.5

                    if fvg is not None and (i - fvg[0]) <= 30 and closes[i] > fvg[1] and sl < fvg[1] < closes[i]:
                        proximal_edge = fvg[1]
                        gap_size = abs(fvg[1] - fvg[2])
                    elif not np.isnan(bull_fvg_top[i]) and sl < bull_fvg_top[i] < closes[i]:
                        proximal_edge = float(bull_fvg_top[i])
                        gap_size = abs(float(bull_fvg_top[i]) - float(bull_fvg_bot[i]))
                    else:
                        entry_cand = closes[i] - 0.35 * (closes[i] - opens[i])
                        if sl < entry_cand < closes[i]:
                            proximal_edge = entry_cand

                    if not np.isnan(proximal_edge) and proximal_edge > sl:
                        risk = proximal_edge - sl
                        min_tp2 = proximal_edge + min_tp2_r * risk
                        max_tp2 = proximal_edge + max_tp2_r * risk
                        signals[i] = 1
                        entry_prices[i] = proximal_edge
                        stop_losses[i] = sl
                        ifvg_sizes[i] = gap_size
                        sweep_wick_ratios[i] = pending_bull_sweep["wick_ratio"]
                        ext_highs = [lvl for _, lvl in active_fractal_highs if min_tp2 <= lvl <= max_tp2]
                        tp2_targets[i] = max(ext_highs) if ext_highs else min_tp2
                        pending_bull_sweep = None

            if pending_bear_sweep is not None:
                bars_since = i - pending_bear_sweep["sweep_bar"]
                if bars_since > self.cfg.ifvg_window:
                    pending_bear_sweep = None
                elif (
                    is_displacement
                    and closes[i] < opens[i]
                    and bear_bias[i]
                    and in_killzone[i]
                    and 30.0 <= rsis[i] <= 64.0
                ):
                    sl = pending_bear_sweep["sweep_wick"] + (0.45 * atrs[i])
                    fvg = pending_bear_sweep["opposing_fvg"]
                    proximal_edge = np.nan
                    gap_size = body * 0.5

                    if fvg is not None and (i - fvg[0]) <= 30 and closes[i] < fvg[2] and closes[i] < fvg[2] < sl:
                        proximal_edge = fvg[2]
                        gap_size = abs(fvg[1] - fvg[2])
                    elif not np.isnan(bear_fvg_bot[i]) and closes[i] < bear_fvg_bot[i] < sl:
                        proximal_edge = float(bear_fvg_bot[i])
                        gap_size = abs(float(bear_fvg_top[i]) - float(bear_fvg_bot[i]))
                    else:
                        entry_cand = closes[i] + 0.35 * (opens[i] - closes[i])
                        if closes[i] < entry_cand < sl:
                            proximal_edge = entry_cand

                    if not np.isnan(proximal_edge) and proximal_edge < sl:
                        risk = sl - proximal_edge
                        min_tp2 = proximal_edge - min_tp2_r * risk
                        max_tp2 = proximal_edge - max_tp2_r * risk
                        signals[i] = -1
                        entry_prices[i] = proximal_edge
                        stop_losses[i] = sl
                        ifvg_sizes[i] = gap_size
                        sweep_wick_ratios[i] = pending_bear_sweep["wick_ratio"]
                        ext_lows = [lvl for _, lvl in active_fractal_lows if max_tp2 <= lvl <= min_tp2]
                        tp2_targets[i] = min(ext_lows) if ext_lows else min_tp2
                        pending_bear_sweep = None

        df["signal"] = signals
        df["limit_entry"] = entry_prices
        df["stop_loss"] = stop_losses
        df["tp2_target"] = tp2_targets

        df["atr_ratio"] = (df["atr_14"] / df["atr_50"].replace(0, np.nan)).fillna(1.0)
        df["ifvg_size_to_atr"] = (ifvg_sizes / df["atr_14"].replace(0, np.nan)).fillna(0.0)
        df["distance_to_200ema"] = (
            (df["close"] - df["htf_ema200"]).abs() / df["atr_14"].replace(0, np.nan)
        ).fillna(0.0)
        df["sweep_wick_to_body_ratio"] = pd.Series(sweep_wick_ratios, index=df.index).fillna(0.0)

        vol_ratio = df["volume"] / df["vol_sma_20"].replace(0, np.nan)
        df["relative_volume_spike"] = vol_ratio.replace([np.inf, -np.inf], np.nan).fillna(1.0)

        return df
