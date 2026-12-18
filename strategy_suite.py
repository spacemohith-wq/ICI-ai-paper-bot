"""16-Strategy Quantitative Engine, Apples-to-Apples Simulator & Multi-Horizon ML Trainer.

Provides 15 rule-based institutional/quantitative strategies alongside the primary
ICT Sweep + IFVG + LightGBM engine (16 strategies total). Every strategy is evaluated
through the exact same strictly-causal, fee-adjusted trade simulator across:
  1. 2-year 1H intraday bars (~729d, max Yahoo Finance 1H lookback)
  2. 10-year 1D macro bars (multi-regime 2016–2026 history)
  3. Multi-horizon walk-forward ML training (combines 10Y Daily + prior 1H trades
     strictly before each OOF test window, with zero lookahead)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class StrategyMeta:
    id: str
    name: str
    short_name: str
    category: str
    description: str
    color: str
    rr_tp1: float = 1.0
    rr_tp2: float = 2.2
    be_r: float = 0.85
    tp1_frac: float = 0.70
    use_limit: bool = False
    limit_wait_bars: int = 10


STRATEGY_CATALOG: Dict[str, StrategyMeta] = {
    "ICT_SMC_ML": StrategyMeta(
        id="ICT_SMC_ML",
        name="ICT Sweep + IFVG + LightGBM",
        short_name="ICT + ML",
        category="Smart Money / AI",
        description="1H fractal liquidity sweep + displacement + IFVG/FVG limit retracement filtered by walk-forward LightGBM.",
        color="#1D4ED8",
        rr_tp1=0.95, rr_tp2=2.2, be_r=0.80, tp1_frac=0.75, use_limit=True, limit_wait_bars=10,
    ),
    "SMC_OB_BOS": StrategyMeta(
        id="SMC_OB_BOS",
        name="SMC Break of Structure + Order Block",
        short_name="SMC BOS + OB",
        category="Smart Money",
        description="Structural break beyond 15-bar pivot followed by retest into the opposing institutional Order Block.",
        color="#2563EB",
        rr_tp1=1.0, rr_tp2=2.4, be_r=0.85, tp1_frac=0.65,
    ),
    "EMA_PULLBACK": StrategyMeta(
        id="EMA_PULLBACK",
        name="20/50 EMA Trend Pullback",
        short_name="EMA Pullback",
        category="Trend Following",
        description="Rejection candle off the 20 EMA inside an aligned 50/200 EMA and Daily 200 EMA macro trend.",
        color="#3B82F6",
        rr_tp1=1.0, rr_tp2=2.3, be_r=0.85, tp1_frac=0.65,
    ),
    "FIBO_GOLDEN_POCKET": StrategyMeta(
        id="FIBO_GOLDEN_POCKET",
        name="Fib 0.618–0.65 Golden Pocket",
        short_name="Fib Pocket",
        category="Structure Retrace",
        description="Impulse swing retracement into the 0.618–0.65 Golden Pocket aligned with EMA 50/200 structure.",
        color="#059669",
        rr_tp1=1.0, rr_tp2=2.4, be_r=0.85, tp1_frac=0.65,
    ),
    "BB_RSI_REVERT": StrategyMeta(
        id="BB_RSI_REVERT",
        name="Bollinger + RSI Mean Reversion",
        short_name="BB + RSI",
        category="Mean Reversion",
        description="Fade outer Bollinger Band closes as RSI(14) turns back out of oversold (<32) or overbought (>68).",
        color="#EC4899",
        rr_tp1=0.95, rr_tp2=1.9, be_r=0.75, tp1_frac=0.70,
    ),
    "ORB_DONCHIAN": StrategyMeta(
        id="ORB_DONCHIAN",
        name="Donchian 20-Bar Breakout",
        short_name="Donchian BO",
        category="Breakout",
        description="Clean breakout past 20-bar high/low with expanding ATR volatility and Daily 200 EMA bias.",
        color="#D97706",
        rr_tp1=1.1, rr_tp2=2.6, be_r=0.90, tp1_frac=0.60,
    ),
    "MACD_SUPERTREND": StrategyMeta(
        id="MACD_SUPERTREND",
        name="MACD + SuperTrend Momentum",
        short_name="SuperTrend",
        category="Momentum",
        description="ATR SuperTrend(10, 3.0) trend confirmed by expanding MACD histogram momentum.",
        color="#0D9488",
        rr_tp1=1.05, rr_tp2=2.4, be_r=0.85, tp1_frac=0.65,
    ),
    "VWAP_ENGULF": StrategyMeta(
        id="VWAP_ENGULF",
        name="Session VWAP + Engulfing",
        short_name="VWAP Engulf",
        category="Order Flow",
        description="Engulfing reversal reclaiming or rejecting rolling 24-bar VWAP inside Daily trend bias.",
        color="#4F46E5",
        rr_tp1=0.95, rr_tp2=2.1, be_r=0.80, tp1_frac=0.70,
    ),
    "TTM_SQUEEZE": StrategyMeta(
        id="TTM_SQUEEZE",
        name="Bollinger–Keltner Squeeze",
        short_name="BB/KC Squeeze",
        category="Volatility",
        description="Volatility squeeze release (BB exits inside Keltner Channel) fired with positive momentum slope.",
        color="#7C3AED",
        rr_tp1=1.1, rr_tp2=2.6, be_r=0.90, tp1_frac=0.60,
    ),
    "ICHIMOKU_CLOUD": StrategyMeta(
        id="ICHIMOKU_CLOUD",
        name="Ichimoku Cloud Breakout",
        short_name="Ichimoku",
        category="Cloud Trend",
        description="Tenkan/Kijun cross with price closing decisively outside causal Kumo cloud boundaries.",
        color="#0284C7",
        rr_tp1=1.05, rr_tp2=2.5, be_r=0.90, tp1_frac=0.60,
    ),
    "RSI2_CONNORS": StrategyMeta(
        id="RSI2_CONNORS",
        name="RSI(2) Macro Pullback",
        short_name="RSI-2 Revert",
        category="Short-Term Reversion",
        description="Extreme 2-period RSI pullback (<12 / >88) fading counter-trend dips inside Daily 200 EMA bias.",
        color="#E11D48",
        rr_tp1=0.95, rr_tp2=1.9, be_r=0.75, tp1_frac=0.75,
    ),
    "SESSION_ORB": StrategyMeta(
        id="SESSION_ORB",
        name="Opening 6H Range Breakout",
        short_name="Session ORB",
        category="Session Breakout",
        description="Breakout beyond the prior 6-bar session range confirmed by ATR expansion and trend.",
        color="#EA580C",
        rr_tp1=1.05, rr_tp2=2.4, be_r=0.85, tp1_frac=0.65,
    ),
    "ZSCORE_REV": StrategyMeta(
        id="ZSCORE_REV",
        name="Z-Score Regime Reversion",
        short_name="Z-Score Rev",
        category="Statistical",
        description="Fade 48-bar price Z-score extremes (|Z| >= 2.15) once bar closes back toward statistical mean.",
        color="#0F766E",
        rr_tp1=0.95, rr_tp2=2.0, be_r=0.80, tp1_frac=0.70,
    ),
    "KELTNER_TREND": StrategyMeta(
        id="KELTNER_TREND",
        name="Keltner + ADX Trend Pullback",
        short_name="Keltner ADX",
        category="Trend Regime",
        description="Pullback to Keltner midline/band during strong directional trend (ADX >= 22) with momentum resume.",
        color="#0369A1",
        rr_tp1=1.05, rr_tp2=2.5, be_r=0.85, tp1_frac=0.65,
    ),
    "STOCH_RSI_MOM": StrategyMeta(
        id="STOCH_RSI_MOM",
        name="Stochastic RSI Momentum Cross",
        short_name="StochRSI",
        category="Oscillator",
        description="Stochastic RSI %K/%D crossover emerging from oversold (<22) or overbought (>78) aligned with EMA50.",
        color="#9333EA",
        rr_tp1=0.95, rr_tp2=2.1, be_r=0.80, tp1_frac=0.70,
    ),
    "CHANDELIER_RIDER": StrategyMeta(
        id="CHANDELIER_RIDER",
        name="ATR Chandelier Trend Rider",
        short_name="Chandelier",
        category="Volatility Trend",
        description="22-bar ATR Chandelier Stop flip confirmed by EMA 50 slope and expanding volume participation.",
        color="#15803D",
        rr_tp1=1.1, rr_tp2=2.7, be_r=0.90, tp1_frac=0.60,
    ),
}

EXTRA_STRATEGY_IDS = [k for k in STRATEGY_CATALOG if k != "ICT_SMC_ML"]


def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False, min_periods=span).mean()


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def _adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    up = df["high"].diff()
    dn = -df["low"].diff()
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    atr = _atr(df, period).replace(0.0, np.nan)
    pdi = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr
    mdi = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr
    dx = (100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0.0, np.nan)).fillna(0.0)
    return dx.ewm(alpha=1.0 / period, adjust=False).mean().fillna(20.0)


def _daily_trend_bias(df_exec: pd.DataFrame, df_1d: pd.DataFrame, is_daily: bool = False) -> pd.Series:
    """Strictly causal Daily 200 EMA bias shifted by 1 completed day."""
    d_close = df_1d["close"]
    d_ema200 = _ema(d_close, 200)
    bias_1d = np.where(d_close > d_ema200, 1, np.where(d_close < d_ema200, -1, 0))
    s_bias = pd.Series(bias_1d, index=df_1d.index).shift(1)
    if is_daily:
        return s_bias.reindex(df_exec.index).fillna(0).astype(int)
    return s_bias.reindex(df_exec.index, method="ffill").fillna(0).astype(int)


def _supertrend_direction(df: pd.DataFrame, period: int = 10, mult: float = 3.0) -> pd.Series:
    atr = _atr(df, period).bfill()
    hl2 = (df["high"] + df["low"]) * 0.5
    upper = (hl2 + mult * atr).to_numpy()
    lower = (hl2 - mult * atr).to_numpy()
    close = df["close"].to_numpy()
    n = len(df)
    direction = np.ones(n, dtype=np.int8)
    final_upper = upper.copy()
    final_lower = lower.copy()

    for i in range(1, n):
        if upper[i] < final_upper[i - 1] or close[i - 1] > final_upper[i - 1]:
            final_upper[i] = upper[i]
        else:
            final_upper[i] = final_upper[i - 1]

        if lower[i] > final_lower[i - 1] or close[i - 1] < final_lower[i - 1]:
            final_lower[i] = lower[i]
        else:
            final_lower[i] = final_lower[i - 1]

        prev_d = direction[i - 1]
        if prev_d == -1 and close[i] > final_upper[i]:
            direction[i] = 1
        elif prev_d == 1 and close[i] < final_lower[i]:
            direction[i] = -1
        else:
            direction[i] = prev_d

    return pd.Series(direction, index=df.index)


def compute_shared_indicators(
    df_exec: pd.DataFrame,
    df_1d: pd.DataFrame,
    is_daily: bool = False,
) -> pd.DataFrame:
    """Computes shared causal indicators once per instrument (supports 1H and 10Y 1D)."""
    out = pd.DataFrame(index=df_exec.index)
    o, h, l, c, v = df_exec["open"], df_exec["high"], df_exec["low"], df_exec["close"], df_exec["volume"]
    out["open"] = o
    out["high"] = h
    out["low"] = l
    out["close"] = c
    out["volume"] = v

    out["ema20"] = _ema(c, 20)
    out["ema50"] = _ema(c, 50)
    out["ema200"] = _ema(c, 200)
    out["atr"] = _atr(df_exec, 14)
    out["atr_pct"] = (out["atr"] / c.replace(0.0, np.nan)).fillna(0.01)
    out["atr_ma"] = out["atr"].rolling(50, min_periods=20).mean()
    out["adx"] = _adx(df_exec, 14)
    out["rsi"] = _rsi(c, 14)
    out["rsi2"] = _rsi(c, 2)
    out["daily_bias"] = _daily_trend_bias(df_exec, df_1d, is_daily=is_daily)
    out["hour_utc"] = df_exec.index.hour if hasattr(df_exec.index, "hour") else 12
    out["trend_dist_atr"] = ((c - out["ema50"]) / out["atr"].replace(0.0, np.nan)).fillna(0.0).clip(-10, 10)
    out["body_ratio"] = ((c - o).abs() / (h - l).replace(0.0, np.nan)).fillna(0.5).clip(0, 1)
    out["vol_ratio"] = (v / v.rolling(20, min_periods=5).mean().replace(0.0, np.nan)).fillna(1.0).clip(0.1, 10.0)
    out["is_daily_flag"] = 1.0 if is_daily else 0.0

    # Bollinger Bands (20, 2)
    bb_mid = c.rolling(20, min_periods=20).mean()
    bb_std = c.rolling(20, min_periods=20).std(ddof=0)
    out["bb_mid"] = bb_mid
    out["bb_up"] = bb_mid + 2.0 * bb_std
    out["bb_dn"] = bb_mid - 2.0 * bb_std

    # Keltner Channel (20, 1.5 ATR)
    kc_mid = _ema(c, 20)
    kc_atr = _atr(df_exec, 20)
    out["kc_mid"] = kc_mid
    out["kc_up"] = kc_mid + 1.5 * kc_atr
    out["kc_dn"] = kc_mid - 1.5 * kc_atr
    out["squeeze_on"] = (out["bb_dn"] > out["kc_dn"]) & (out["bb_up"] < out["kc_up"])
    out["squeeze_mom"] = c - ((h.rolling(20).max() + l.rolling(20).min()) * 0.5 + bb_mid) * 0.5

    # Donchian 20-bar & Session 6-bar ranges (strictly prior bars)
    out["dc_high"] = h.shift(1).rolling(20, min_periods=20).max()
    out["dc_low"] = l.shift(1).rolling(20, min_periods=20).min()
    out["orb_high"] = h.shift(1).rolling(6, min_periods=6).max()
    out["orb_low"] = l.shift(1).rolling(6, min_periods=6).min()
    out["orb_mid_range"] = (out["orb_high"] - out["orb_low"]) / out["atr"].replace(0.0, np.nan)

    # MACD (12, 26, 9) & SuperTrend
    macd_line = _ema(c, 12) - _ema(c, 26)
    macd_sig = macd_line.ewm(span=9, adjust=False, min_periods=9).mean()
    out["macd_hist"] = macd_line - macd_sig
    out["st_dir"] = _supertrend_direction(df_exec, period=10, mult=3.0)

    # Rolling 24-bar VWAP
    tp = (h + l + c) / 3.0
    v_eff = v.where(v > 0, 1.0)
    out["vwap24"] = (tp * v_eff).rolling(24, min_periods=12).sum() / v_eff.rolling(24, min_periods=12).sum()

    # Causal Swing High/Low (30-bar for Fibo, 15-bar for SMC BOS)
    out["sw_high"] = h.shift(1).rolling(30, min_periods=20).max()
    out["sw_low"] = l.shift(1).rolling(30, min_periods=20).min()
    out["piv15_high"] = h.shift(1).rolling(15, min_periods=10).max()
    out["piv15_low"] = l.shift(1).rolling(15, min_periods=10).min()

    # Causal Ichimoku
    tenkan = (h.rolling(9, min_periods=9).max() + l.rolling(9, min_periods=9).min()) * 0.5
    kijun = (h.rolling(26, min_periods=26).max() + l.rolling(26, min_periods=26).min()) * 0.5
    span_a = ((tenkan + kijun) * 0.5).shift(26)
    span_b = ((h.rolling(52, min_periods=52).max() + l.rolling(52, min_periods=52).min()) * 0.5).shift(26)
    out["tenkan"] = tenkan
    out["kijun"] = kijun
    out["kumo_top"] = pd.concat([span_a, span_b], axis=1).max(axis=1)
    out["kumo_bot"] = pd.concat([span_a, span_b], axis=1).min(axis=1)

    # Statistical 48-bar Z-Score
    z_mean = c.rolling(48, min_periods=24).mean()
    z_std = c.rolling(48, min_periods=24).std(ddof=0).replace(0.0, np.nan)
    out["zscore"] = ((c - z_mean) / z_std).fillna(0.0).clip(-6.0, 6.0)

    # Stochastic RSI (14, 14, 3, 3)
    rsi14 = out["rsi"]
    r_lo = rsi14.rolling(14, min_periods=14).min()
    r_hi = rsi14.rolling(14, min_periods=14).max()
    stoch_raw = ((rsi14 - r_lo) / (r_hi - r_lo).replace(0.0, np.nan) * 100.0).fillna(50.0)
    out["srsi_k"] = stoch_raw.rolling(3, min_periods=2).mean().fillna(50.0)
    out["srsi_d"] = out["srsi_k"].rolling(3, min_periods=2).mean().fillna(50.0)

    # Chandelier 22-bar Exit Levels (strictly causal using prior bar bounds)
    atr22 = _atr(df_exec, 22)
    out["chand_long"] = h.shift(1).rolling(22, min_periods=22).max() - 3.0 * atr22.shift(1)
    out["chand_short"] = l.shift(1).rolling(22, min_periods=22).min() + 3.0 * atr22.shift(1)
    return out


def _cooldown_filter(sig: np.ndarray, min_gap: int = 8) -> np.ndarray:
    """Prevents stacking repeated entries within the same swing impulse."""
    out = np.zeros_like(sig)
    last_i = -min_gap - 1
    for i in range(len(sig)):
        if sig[i] != 0 and (i - last_i) >= min_gap:
            out[i] = sig[i]
            last_i = i
    return out


def generate_strategy_signals(strategy_id: str, ind: pd.DataFrame, min_gap: int = 8) -> pd.DataFrame:
    """Returns standardized signal DataFrame with ML context features attached."""
    meta = STRATEGY_CATALOG[strategy_id]
    c, o, h, l = ind["close"], ind["open"], ind["high"], ind["low"]
    atr = ind["atr"].replace(0.0, np.nan)
    bias = ind["daily_bias"]

    raw = np.zeros(len(ind), dtype=np.int8)
    conf = np.full(len(ind), 0.55, dtype=float)
    sl_dist = (atr * 1.55).fillna(c * 0.012)

    if strategy_id == "SMC_OB_BOS":
        # Structural BOS within last 5 bars + pullback into opposing candle zone + strong rejection close
        bos_bull_recent = (c > ind["piv15_high"]).rolling(6, min_periods=1).max().shift(1).fillna(0) > 0
        bos_bear_recent = (c < ind["piv15_low"]).rolling(6, min_periods=1).max().shift(1).fillna(0) > 0
        pullback_bull = (l <= ind["ema20"]) & (c > o) & (c > ind["ema20"]) & (ind["body_ratio"] >= 0.45)
        pullback_bear = (h >= ind["ema20"]) & (c < o) & (c < ind["ema20"]) & (ind["body_ratio"] >= 0.45)
        bull = (bias >= 0) & bos_bull_recent & pullback_bull & (ind["rsi"] < 68)
        bear = (bias <= 0) & bos_bear_recent & pullback_bear & (ind["rsi"] > 32)
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        sl_dist = (atr * 1.60).fillna(c * 0.013)
        conf = np.where((bias == raw) & (raw != 0), 0.65, 0.57)

    elif strategy_id == "EMA_PULLBACK":
        bull = (
            (bias >= 0) & (ind["ema20"] > ind["ema50"])
            & (l <= ind["ema20"] * 1.0015) & (c > ind["ema20"]) & (c > o)
            & (ind["rsi"] > 45) & (ind["rsi"] < 66) & (ind["body_ratio"] > 0.35)
        )
        bear = (
            (bias <= 0) & (ind["ema20"] < ind["ema50"])
            & (h >= ind["ema20"] * 0.9985) & (c < ind["ema20"]) & (c < o)
            & (ind["rsi"] < 55) & (ind["rsi"] > 34) & (ind["body_ratio"] > 0.35)
        )
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        sl_dist = (atr * 1.55).fillna(c * 0.012)
        conf = np.where((bias == raw) & (raw != 0), 0.62, 0.54)

    elif strategy_id == "FIBO_GOLDEN_POCKET":
        rng = (ind["sw_high"] - ind["sw_low"]).replace(0.0, np.nan)
        bull_hi, bull_lo = ind["sw_high"] - 0.58 * rng, ind["sw_high"] - 0.70 * rng
        bear_lo, bear_hi = ind["sw_low"] + 0.58 * rng, ind["sw_low"] + 0.70 * rng
        bull = (bias >= 0) & (ind["ema50"] > ind["ema200"]) & (l <= bull_hi) & (l >= bull_lo) & (c > o) & (c > bull_hi)
        bear = (bias <= 0) & (ind["ema50"] < ind["ema200"]) & (h >= bear_lo) & (h <= bear_hi) & (c < o) & (c < bear_lo)
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        sl_dist = (atr * 1.65).fillna(c * 0.013)
        conf = np.where((bias == raw) & (raw != 0), 0.63, 0.56)

    elif strategy_id == "BB_RSI_REVERT":
        prev_l, prev_h, prev_rsi = l.shift(1), h.shift(1), ind["rsi"].shift(1)
        bull = ((prev_l <= ind["bb_dn"].shift(1)) | (l <= ind["bb_dn"])) & (prev_rsi < 32) & (ind["rsi"] > prev_rsi) & (c > o)
        bear = ((prev_h >= ind["bb_up"].shift(1)) | (h >= ind["bb_up"])) & (prev_rsi > 68) & (ind["rsi"] < prev_rsi) & (c < o)
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        sl_dist = (atr * 1.45).fillna(c * 0.011)
        conf = np.where(np.abs(ind["rsi"] - 50) > 19, 0.61, 0.54)

    elif strategy_id == "ORB_DONCHIAN":
        vol_ok = ind["atr"] >= (ind["atr_ma"] * 0.95)
        bull = (bias >= 0) & vol_ok & (c > ind["dc_high"]) & (c.shift(1) <= ind["dc_high"])
        bear = (bias <= 0) & vol_ok & (c < ind["dc_low"]) & (c.shift(1) >= ind["dc_low"])
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        sl_dist = (atr * 1.80).fillna(c * 0.014)
        conf = np.where((bias == raw) & (raw != 0), 0.62, 0.55)

    elif strategy_id == "MACD_SUPERTREND":
        mh, mh_prev, st = ind["macd_hist"], ind["macd_hist"].shift(1), ind["st_dir"]
        bull_trig = (st == 1) & ((st.shift(1) == -1) | ((mh > 0) & (mh_prev <= 0)))
        bear_trig = (st == -1) & ((st.shift(1) == 1) | ((mh < 0) & (mh_prev >= 0)))
        bull = (bias >= 0) & bull_trig & (mh > mh_prev)
        bear = (bias <= 0) & bear_trig & (mh < mh_prev)
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        sl_dist = (atr * 1.70).fillna(c * 0.013)
        conf = np.where((bias == raw) & (raw != 0), 0.61, 0.54)

    elif strategy_id == "VWAP_ENGULF":
        prev_o, prev_c, vwap = o.shift(1), c.shift(1), ind["vwap24"]
        bull_eng = (prev_c < prev_o) & (c > o) & (c >= prev_o) & (o <= prev_c)
        bear_eng = (prev_c > prev_o) & (c < o) & (c <= prev_o) & (o >= prev_c)
        bull = (bias >= 0) & bull_eng & (l <= vwap * 1.003) & (c >= vwap * 0.998)
        bear = (bias <= 0) & bear_eng & (h >= vwap * 0.997) & (c <= vwap * 1.002)
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        sl_dist = (atr * 1.50).fillna(c * 0.011)
        conf = np.where((bias == raw) & (raw != 0), 0.60, 0.53)

    elif strategy_id == "TTM_SQUEEZE":
        sq_prev = ind["squeeze_on"].shift(1).fillna(False).astype(bool)
        sq_now = ind["squeeze_on"].fillna(False).astype(bool)
        release = sq_prev & (~sq_now)
        mom = ind["squeeze_mom"]
        bull = (bias >= 0) & release & (mom > 0) & (mom > mom.shift(1))
        bear = (bias <= 0) & release & (mom < 0) & (mom < mom.shift(1))
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        sl_dist = (atr * 1.75).fillna(c * 0.014)
        conf = np.where((bias == raw) & (raw != 0), 0.64, 0.56)

    elif strategy_id == "ICHIMOKU_CLOUD":
        tk_up = (ind["tenkan"] > ind["kijun"]) & (ind["tenkan"].shift(1) <= ind["kijun"].shift(1))
        tk_dn = (ind["tenkan"] < ind["kijun"]) & (ind["tenkan"].shift(1) >= ind["kijun"].shift(1))
        bull = (bias >= 0) & (c > ind["kumo_top"]) & tk_up
        bear = (bias <= 0) & (c < ind["kumo_bot"]) & tk_dn
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        sl_dist = (atr * 1.85).fillna(c * 0.015)
        conf = np.where((bias == raw) & (raw != 0), 0.63, 0.55)

    elif strategy_id == "RSI2_CONNORS":
        bull = (bias == 1) & (c > ind["ema200"]) & (ind["rsi2"].shift(1) < 12) & (ind["rsi2"] > ind["rsi2"].shift(1)) & (c > o)
        bear = (bias == -1) & (c < ind["ema200"]) & (ind["rsi2"].shift(1) > 88) & (ind["rsi2"] < ind["rsi2"].shift(1)) & (c < o)
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        sl_dist = (atr * 1.55).fillna(c * 0.012)
        conf = np.where((bias == raw) & (raw != 0), 0.63, 0.55)

    elif strategy_id == "SESSION_ORB":
        compact_range = (ind["orb_mid_range"] >= 0.8) & (ind["orb_mid_range"] <= 3.6)
        vol_exp = ind["atr"] >= ind["atr_ma"] * 0.90
        bull = (bias >= 0) & compact_range & vol_exp & (c > ind["orb_high"]) & (c.shift(1) <= ind["orb_high"])
        bear = (bias <= 0) & compact_range & vol_exp & (c < ind["orb_low"]) & (c.shift(1) >= ind["orb_low"])
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        sl_dist = (atr * 1.65).fillna(c * 0.013)
        conf = np.where((bias == raw) & (raw != 0), 0.61, 0.54)

    elif strategy_id == "ZSCORE_REV":
        z, zp = ind["zscore"], ind["zscore"].shift(1)
        bull = (zp <= -2.15) & (z > zp) & (c > o)
        bear = (zp >= 2.15) & (z < zp) & (c < o)
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        sl_dist = (atr * 1.55).fillna(c * 0.012)
        conf = np.where(np.abs(zp) >= 2.6, 0.63, 0.55)

    elif strategy_id == "KELTNER_TREND":
        trending = ind["adx"] >= 22.0
        bull = (bias >= 0) & trending & (ind["ema20"] > ind["ema50"]) & (l <= ind["kc_mid"]) & (c > ind["kc_mid"]) & (c > o) & (ind["macd_hist"] > 0)
        bear = (bias <= 0) & trending & (ind["ema20"] < ind["ema50"]) & (h >= ind["kc_mid"]) & (c < ind["kc_mid"]) & (c < o) & (ind["macd_hist"] < 0)
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        sl_dist = (atr * 1.65).fillna(c * 0.013)
        conf = np.where(ind["adx"] >= 28.0, 0.64, 0.56)

    elif strategy_id == "STOCH_RSI_MOM":
        k, d_line = ind["srsi_k"], ind["srsi_d"]
        cross_up = (k > d_line) & (k.shift(1) <= d_line.shift(1)) & (k.shift(1) < 24.0)
        cross_dn = (k < d_line) & (k.shift(1) >= d_line.shift(1)) & (k.shift(1) > 76.0)
        bull = (bias >= 0) & (c > ind["ema50"]) & cross_up & (c > o)
        bear = (bias <= 0) & (c < ind["ema50"]) & cross_dn & (c < o)
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        sl_dist = (atr * 1.50).fillna(c * 0.012)
        conf = np.where((bias == raw) & (raw != 0), 0.62, 0.54)

    elif strategy_id == "CHANDELIER_RIDER":
        flip_up = (c > ind["chand_short"]) & (c.shift(1) <= ind["chand_short"].shift(1))
        flip_dn = (c < ind["chand_long"]) & (c.shift(1) >= ind["chand_long"].shift(1))
        ema_up = ind["ema50"] > ind["ema50"].shift(3)
        ema_dn = ind["ema50"] < ind["ema50"].shift(3)
        bull = (bias >= 0) & flip_up & ema_up & (ind["vol_ratio"] >= 0.95)
        bear = (bias <= 0) & flip_dn & ema_dn & (ind["vol_ratio"] >= 0.95)
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        sl_dist = (atr * 1.85).fillna(c * 0.015)
        conf = np.where(ind["vol_ratio"] >= 1.3, 0.64, 0.56)

    filtered = _cooldown_filter(raw.astype(np.int8), min_gap=min_gap)
    entry = c.to_numpy(dtype=float)
    risk = np.maximum(sl_dist.to_numpy(dtype=float), np.maximum(entry * 0.0020, 1e-6))
    sl = np.where(filtered == 1, entry - risk, np.where(filtered == -1, entry + risk, np.nan))
    tp2 = np.where(
        filtered == 1, entry + risk * meta.rr_tp2,
        np.where(filtered == -1, entry - risk * meta.rr_tp2, np.nan),
    )

    return pd.DataFrame(
        {
            "open": o,
            "high": h,
            "low": l,
            "close": c,
            "signal": filtered,
            "limit_entry": np.where(filtered != 0, entry, np.nan),
            "stop_loss": sl,
            "tp2_target": tp2,
            "confidence": conf,
            "rsi": ind["rsi"],
            "atr_pct": ind["atr_pct"],
            "adx": ind["adx"],
            "trend_dist_atr": ind["trend_dist_atr"],
            "body_ratio": ind["body_ratio"],
            "vol_ratio": ind["vol_ratio"],
            "daily_bias": ind["daily_bias"],
            "zscore": ind["zscore"],
            "hour_utc": ind["hour_utc"],
            "is_daily_flag": ind["is_daily_flag"],
        },
        index=ind.index,
    )


ML_FEATURE_COLS = [
    "rsi", "atr_pct", "adx", "trend_dist_atr", "body_ratio",
    "vol_ratio", "daily_bias", "zscore", "hour_utc", "is_daily_flag",
]


def backtest_strategy_on_symbol(
    sig_df: pd.DataFrame,
    meta: StrategyMeta,
    market: str,
    slippage_bps: float = 1.5,
    fee_bps: float = 2.0,
    fixed_fee_inr: float = 0.0,
    risk_inr: float = 750.0,
    max_hold_bars: int = 42,
    use_limit_entry: Optional[bool] = None,
    limit_wait_bars: Optional[int] = None,
    symbol: str = "",
) -> List[Dict[str, Any]]:
    """Unified, strictly-causal, fee-adjusted trade simulator used identically by ALL 16 strategies."""
    if sig_df is None or sig_df.empty or "signal" not in sig_df.columns:
        return []

    use_lim = meta.use_limit if use_limit_entry is None else use_limit_entry
    wait_b = meta.limit_wait_bars if limit_wait_bars is None else limit_wait_bars

    sigs = sig_df["signal"].to_numpy()
    highs = sig_df["high"].to_numpy(dtype=float)
    lows = sig_df["low"].to_numpy(dtype=float)
    closes = sig_df["close"].to_numpy(dtype=float)
    entries = sig_df["limit_entry"].to_numpy(dtype=float) if "limit_entry" in sig_df.columns else closes
    sls = sig_df["stop_loss"].to_numpy(dtype=float)
    tps = sig_df["tp2_target"].to_numpy(dtype=float)
    idx = sig_df.index

    feat_arrays = {
        col: sig_df[col].to_numpy(dtype=float) if col in sig_df.columns else np.zeros(len(sig_df), dtype=float)
        for col in ML_FEATURE_COLS
    }

    n = len(sig_df)
    trades: List[Dict[str, Any]] = []
    leg_bps = (slippage_bps + fee_bps) / 10_000.0
    start_i = min(200, max(0, n // 4))
    i = start_i

    while i < n - 2:
        d = int(sigs[i])
        if d == 0:
            i += 1
            continue

        entry = float(entries[i])
        init_sl = float(sls[i])
        tp2_px = float(tps[i])
        risk = abs(entry - init_sl)
        if not np.isfinite(entry) or not np.isfinite(risk) or not np.isfinite(tp2_px) or risk <= 0:
            i += 1
            continue

        fill_i = i
        if use_lim:
            filled = False
            for w in range(i + 1, min(i + wait_b + 1, n - 1)):
                if (d == 1 and lows[w] <= init_sl) or (d == -1 and highs[w] >= init_sl):
                    break
                if (d == 1 and lows[w] <= entry) or (d == -1 and highs[w] >= entry):
                    fill_i = w
                    filled = True
                    break
            if not filled:
                i += 1
                continue

        be_px = entry + d * meta.be_r * risk
        tp1_px = entry + d * meta.rr_tp1 * risk
        cur_sl = init_sl
        be_on = False
        tp1_hit = False
        realized_gross_r = 0.0
        exit_i = min(fill_i + max_hold_bars, n - 1)
        reason = "TIME_EXIT"

        qty = risk_inr / risk
        roundtrip_fee_inr = (entry * qty * leg_bps + fixed_fee_inr) * 2.0
        fee_r = roundtrip_fee_inr / max(risk_inr, 1.0)
        tp1_w = meta.tp1_frac
        rem_w = 1.0 - tp1_w

        for j in range(fill_i + 1, min(fill_i + max_hold_bars + 1, n)):
            hi, lo = highs[j], lows[j]
            if (d == 1 and lo <= cur_sl) or (d == -1 and hi >= cur_sl):
                w_left = rem_w if tp1_hit else 1.0
                realized_gross_r += (d * (cur_sl - entry) / risk) * w_left
                reason = "BE_STOP" if be_on else "STOP_LOSS"
                exit_i = j
                break
            if not be_on and ((d == 1 and hi >= be_px) or (d == -1 and lo <= be_px)):
                cur_sl = entry
                be_on = True
            if not tp1_hit and ((d == 1 and hi >= tp1_px) or (d == -1 and lo <= tp1_px)):
                realized_gross_r += meta.rr_tp1 * tp1_w
                tp1_hit = True
                cur_sl = entry
                be_on = True
            if tp1_hit and ((d == 1 and hi >= tp2_px) or (d == -1 and lo <= tp2_px)):
                realized_gross_r += meta.rr_tp2 * rem_w
                reason = "TP2_RUNNER"
                exit_i = j
                break
        else:
            w_left = rem_w if tp1_hit else 1.0
            realized_gross_r += (d * (closes[exit_i] - entry) / risk) * w_left

        net_r = realized_gross_r - fee_r
        rec: Dict[str, Any] = {
            "symbol": symbol,
            "market": market,
            "entry_time": idx[i].isoformat(),
            "exit_time": idx[exit_i].isoformat(),
            "month": idx[exit_i].strftime("%Y-%m"),
            "direction": d,
            "gross_r": round(float(realized_gross_r), 4),
            "fee_r": round(float(fee_r), 4),
            "r_mult": round(float(net_r), 4),
            "win": bool(net_r > 0),
            "be_scratch": bool(reason == "BE_STOP" and not tp1_hit),
            "reason": reason,
            "feat": [
                float(feat_arrays[col][i]) if np.isfinite(feat_arrays[col][i]) else 0.0
                for col in ML_FEATURE_COLS
            ],
        }
        trades.append(rec)
        i = exit_i + 1

    return trades


def _make_ml_model() -> Any:
    try:
        import lightgbm as lgb
        return lgb.LGBMClassifier(
            n_estimators=130, learning_rate=0.04, max_depth=4,
            num_leaves=14, min_child_samples=25, subsample=0.8,
            colsample_bytree=0.8, random_state=42, verbosity=-1,
        )
    except Exception:
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(
            max_iter=85, learning_rate=0.05, max_depth=4,
            min_samples_leaf=25, random_state=42,
        )


def evaluate_walk_forward_ml_filter(
    trades_1h: List[Dict[str, Any]],
    extra_macro_trades: Optional[List[Dict[str, Any]]] = None,
    min_train_trades: int = 160,
) -> Optional[Dict[str, Any]]:
    """Multi-horizon expanding walk-forward ML trainer (trains on 10Y Daily + prior 1H, tests OOF on 1H)."""
    valid_1h = [t for t in trades_1h if "feat" in t and len(t["feat"]) == len(ML_FEATURE_COLS)]
    if len(valid_1h) < 120:
        return None

    ordered_1h = sorted(valid_1h, key=lambda x: x["exit_time"])
    valid_macro = [
        t for t in (extra_macro_trades or [])
        if "feat" in t and len(t["feat"]) == len(ML_FEATURE_COLS)
    ]

    n = len(ordered_1h)
    oof_probs = np.full(n, np.nan, dtype=float)
    test_start = max(min(min_train_trades, int(n * 0.5)), 60)
    block_size = max(40, (n - test_start) // 4)
    purge = 10

    for start in range(test_start, n, block_size):
        end = min(n, start + block_size)
        tr_end = max(0, start - purge)
        cutoff_iso = ordered_1h[tr_end]["exit_time"] if tr_end < n else ordered_1h[-1]["exit_time"]

        # Combine strictly earlier 10Y Daily trades + strictly earlier 1H trades (zero lookahead!)
        train_pool = [t for t in valid_macro if t["exit_time"] < cutoff_iso] + ordered_1h[:tr_end]
        if len(train_pool) < 90:
            continue

        X_tr = np.array([t["feat"] for t in train_pool], dtype=float)
        y_tr = np.array([1 if t["win"] else 0 for t in train_pool], dtype=int)
        X_te = np.array([t["feat"] for t in ordered_1h[start:end]], dtype=float)
        if len(np.unique(y_tr)) < 2:
            oof_probs[start:end] = float(y_tr.mean())
            continue
        model = _make_ml_model()
        model.fit(X_tr, y_tr)
        oof_probs[start:end] = model.predict_proba(X_te)[:, 1]

    mask = np.isfinite(oof_probs)
    if mask.sum() < 40:
        return None

    best = None
    for thr in (0.48, 0.50, 0.52, 0.55, 0.58):
        sel = mask & (oof_probs >= thr)
        if sel.sum() < max(25, int(mask.sum() * 0.15)):
            continue
        rs = np.array([ordered_1h[k]["r_mult"] for k in np.where(sel)[0]], dtype=float)
        wr = float((rs > 0).mean() * 100.0)
        exp_r = float(rs.mean())
        gp = float(rs[rs > 0].sum())
        gl = float(abs(rs[rs < 0].sum()))
        pf = round(gp / gl, 2) if gl > 0 else (9.99 if gp > 0 else 0.0)
        if best is None or exp_r > best["expectancy_r"]:
            best = {
                "threshold": thr,
                "oof_approved": int(sel.sum()),
                "oof_evaluated": int(mask.sum()),
                "train_samples_total": int(len(valid_macro) + len(ordered_1h)),
                "win_rate_pct": round(wr, 1),
                "profit_factor": pf,
                "expectancy_r": round(exp_r, 3),
            }
    return best


def summarize_backtest_trades(
    trades: List[Dict[str, Any]],
    risk_pct: float = 0.0075,
    max_cohorts: int = 12,
) -> Dict[str, Any]:
    """Computes apples-to-apples fee-adjusted performance statistics & 12M cohorts."""
    if not trades:
        return {
            "total_trades": 0,
            "win_rate_pct": 0.0,
            "non_loss_rate_pct": 0.0,
            "be_rate_pct": 0.0,
            "profit_factor": 0.0,
            "expectancy_r": 0.0,
            "avg_fee_r": 0.0,
            "net_return_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "score": 0.0,
            "by_market": {},
            "monthly_cohorts": [],
        }

    rs = np.array([t["r_mult"] for t in trades], dtype=float)
    fees = np.array([t.get("fee_r", 0.0) for t in trades], dtype=float)
    be_flags = np.array([1 if t.get("be_scratch") else 0 for t in trades], dtype=int)
    wins = rs[rs > 0]
    losses = rs[rs < 0]
    wr = float((rs > 0).mean() * 100.0)
    non_loss_pct = float(((rs > 0) | (be_flags == 1)).mean() * 100.0)
    be_pct = float((be_flags == 1).mean() * 100.0)
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(abs(losses.sum())) if len(losses) else 0.0
    pf = round(gp / gl, 2) if gl > 0 else (9.99 if gp > 0 else 0.0)
    exp_r = float(rs.mean())

    eq = 1.0
    peak = 1.0
    max_dd = 0.0
    for r in rs:
        eq *= max(0.25, 1.0 + r * risk_pct)
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak
        if dd > max_dd:
            max_dd = dd

    sample_factor = min(1.0, len(rs) / 140.0)
    raw_score = wr * 0.42 + min(pf, 3.0) * 18.0 + max(exp_r, -0.5) * 32.0 - max_dd * 18.0
    score = round(max(0.0, raw_score * (0.62 + 0.38 * sample_factor)), 1)

    by_market: Dict[str, Dict[str, Any]] = {}
    for mkt in sorted({t["market"] for t in trades}):
        mt = [t for t in trades if t["market"] == mkt]
        mrs = np.array([t["r_mult"] for t in mt], dtype=float)
        mgp = float(mrs[mrs > 0].sum())
        mgl = float(abs(mrs[mrs < 0].sum()))
        by_market[mkt] = {
            "trades": len(mt),
            "win_rate_pct": round(float((mrs > 0).mean() * 100.0), 1),
            "profit_factor": round(mgp / mgl, 2) if mgl > 0 else (9.99 if mgp > 0 else 0.0),
            "expectancy_r": round(float(mrs.mean()), 3),
        }

    months = sorted({t["month"] for t in trades})[-max_cohorts:]
    cohorts = []
    for mo in months:
        m_trades = [t for t in trades if t["month"] == mo]
        mr = np.array([t["r_mult"] for t in m_trades], dtype=float)
        cohorts.append(
            {
                "month": mo,
                "trades": int(len(mr)),
                "win_rate_pct": round(float((mr > 0).mean() * 100.0), 1),
                "sum_r": round(float(mr.sum()), 2),
            }
        )

    return {
        "total_trades": int(len(rs)),
        "win_rate_pct": round(wr, 1),
        "non_loss_rate_pct": round(non_loss_pct, 1),
        "be_rate_pct": round(be_pct, 1),
        "profit_factor": pf,
        "expectancy_r": round(exp_r, 3),
        "avg_fee_r": round(float(fees.mean()), 3),
        "net_return_pct": round((eq - 1.0) * 100.0, 2),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "score": score,
        "by_market": by_market,
        "monthly_cohorts": cohorts,
    }
