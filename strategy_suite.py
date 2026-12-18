"""16-Strategy Quantitative Engine with Regime Routing, Fee-to-Risk Gate & ML Scoring.

Upgrades over v1:
  - Market regime routing (ADX + ATR expansion) for trend vs. mean-reversion models
  - Fee-to-risk rejection gate (fee_r <= max_fee_r) to stop tight-stop brokerage bleed
  - Multi-horizon expanding walk-forward ML probability scoring + per-strategy model fitter
  - Ensemble weight calculator (positive fee-adjusted expectancy & PF allocation)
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
    regime_mode: str = "trend"          # "trend" | "revert" | "hybrid"
    rr_tp1: float = 1.0
    rr_tp2: float = 2.2
    be_r: float = 0.85
    tp1_frac: float = 0.70
    use_limit: bool = False
    limit_wait_bars: int = 10
    max_fee_r: float = 0.14


STRATEGY_CATALOG: Dict[str, StrategyMeta] = {
    "ICT_SMC_ML": StrategyMeta(
        id="ICT_SMC_ML", name="ICT Sweep + IFVG + LightGBM", short_name="ICT + ML",
        category="Smart Money / AI", color="#B45309", regime_mode="hybrid",
        rr_tp1=0.95, rr_tp2=2.2, be_r=0.80, tp1_frac=0.75, use_limit=True, limit_wait_bars=10, max_fee_r=0.16,
        description="1H fractal liquidity sweep + displacement + IFVG retracement filtered by walk-forward LightGBM.",
    ),
    "SMC_OB_BOS": StrategyMeta(
        id="SMC_OB_BOS", name="SMC Break of Structure + Order Block", short_name="SMC BOS + OB",
        category="Smart Money", color="#92400E", regime_mode="trend",
        rr_tp1=1.0, rr_tp2=2.4, be_r=0.85, tp1_frac=0.65, max_fee_r=0.14,
        description="Structural break beyond 15-bar pivot followed by retest into opposing Order Block.",
    ),
    "EMA_PULLBACK": StrategyMeta(
        id="EMA_PULLBACK", name="20/50 EMA Trend Pullback", short_name="EMA Pullback",
        category="Trend Following", color="#2563EB", regime_mode="trend",
        rr_tp1=1.0, rr_tp2=2.3, be_r=0.85, tp1_frac=0.65, max_fee_r=0.13,
        description="Rejection candle off 20 EMA inside aligned 50/200 & Daily 200 EMA trend.",
    ),
    "FIBO_GOLDEN_POCKET": StrategyMeta(
        id="FIBO_GOLDEN_POCKET", name="Fib 0.618–0.65 Golden Pocket", short_name="Fib Pocket",
        category="Structure Retrace", color="#059669", regime_mode="hybrid",
        rr_tp1=1.0, rr_tp2=2.4, be_r=0.85, tp1_frac=0.65, max_fee_r=0.14,
        description="Impulse swing retracement into 0.618–0.65 Golden Pocket with EMA structure.",
    ),
    "BB_RSI_REVERT": StrategyMeta(
        id="BB_RSI_REVERT", name="Bollinger + RSI Mean Reversion", short_name="BB + RSI",
        category="Mean Reversion", color="#D97706", regime_mode="revert",
        rr_tp1=0.95, rr_tp2=1.9, be_r=0.75, tp1_frac=0.70, max_fee_r=0.13,
        description="Fade outer Bollinger closes as RSI(14) turns from <32 or >68 in calm regimes.",
    ),
    "ORB_DONCHIAN": StrategyMeta(
        id="ORB_DONCHIAN", name="Donchian 20-Bar Breakout", short_name="Donchian BO",
        category="Breakout", color="#78350F", regime_mode="trend",
        rr_tp1=1.1, rr_tp2=2.6, be_r=0.90, tp1_frac=0.60, max_fee_r=0.14,
        description="Breakout past 20-bar high/low with expanding ATR and Daily 200 EMA bias.",
    ),
    "MACD_SUPERTREND": StrategyMeta(
        id="MACD_SUPERTREND", name="MACD + SuperTrend Momentum", short_name="SuperTrend",
        category="Momentum", color="#0D9488", regime_mode="trend",
        rr_tp1=1.05, rr_tp2=2.4, be_r=0.85, tp1_frac=0.65, max_fee_r=0.14,
        description="ATR SuperTrend(10, 3.0) trend confirmed by expanding MACD histogram.",
    ),
    "VWAP_ENGULF": StrategyMeta(
        id="VWAP_ENGULF", name="Session VWAP + Engulfing", short_name="VWAP Engulf",
        category="Order Flow", color="#4F46E5", regime_mode="hybrid",
        rr_tp1=0.95, rr_tp2=2.1, be_r=0.80, tp1_frac=0.70, max_fee_r=0.13,
        description="Engulfing reversal reclaiming or rejecting rolling 24-bar VWAP inside trend bias.",
    ),
    "TTM_SQUEEZE": StrategyMeta(
        id="TTM_SQUEEZE", name="Bollinger–Keltner Squeeze", short_name="BB/KC Squeeze",
        category="Volatility", color="#A16207", regime_mode="trend",
        rr_tp1=1.1, rr_tp2=2.6, be_r=0.90, tp1_frac=0.60, max_fee_r=0.14,
        description="Volatility squeeze release (BB exits inside Keltner) with momentum slope.",
    ),
    "ICHIMOKU_CLOUD": StrategyMeta(
        id="ICHIMOKU_CLOUD", name="Ichimoku Cloud Breakout", short_name="Ichimoku",
        category="Cloud Trend", color="#0284C7", regime_mode="trend",
        rr_tp1=1.05, rr_tp2=2.5, be_r=0.90, tp1_frac=0.60, max_fee_r=0.14,
        description="Tenkan/Kijun cross outside causal Kumo cloud boundaries.",
    ),
    "RSI2_CONNORS": StrategyMeta(
        id="RSI2_CONNORS", name="RSI(2) Macro Pullback", short_name="RSI-2 Revert",
        category="Short-Term Reversion", color="#CA8A04", regime_mode="revert",
        rr_tp1=0.95, rr_tp2=1.9, be_r=0.75, tp1_frac=0.75, max_fee_r=0.12,
        description="Extreme 2-period RSI pullback (<12 / >88) inside Daily 200 EMA bias.",
    ),
    "SESSION_ORB": StrategyMeta(
        id="SESSION_ORB", name="Opening 6H Range Breakout", short_name="Session ORB",
        category="Session Breakout", color="#EA580C", regime_mode="trend",
        rr_tp1=1.05, rr_tp2=2.4, be_r=0.85, tp1_frac=0.65, max_fee_r=0.14,
        description="Breakout beyond prior 6-bar session range with ATR expansion.",
    ),
    "ZSCORE_REV": StrategyMeta(
        id="ZSCORE_REV", name="Z-Score Regime Reversion", short_name="Z-Score Rev",
        category="Statistical", color="#0F766E", regime_mode="revert",
        rr_tp1=0.95, rr_tp2=2.0, be_r=0.80, tp1_frac=0.70, max_fee_r=0.12,
        description="Fade 48-bar Z-score extremes (|Z| >= 2.15) once bar closes back to mean.",
    ),
    "KELTNER_TREND": StrategyMeta(
        id="KELTNER_TREND", name="Keltner + ADX Trend Pullback", short_name="Keltner ADX",
        category="Trend Regime", color="#0369A1", regime_mode="trend",
        rr_tp1=1.05, rr_tp2=2.5, be_r=0.85, tp1_frac=0.65, max_fee_r=0.13,
        description="Pullback to Keltner midline during strong directional trend (ADX >= 22).",
    ),
    "STOCH_RSI_MOM": StrategyMeta(
        id="STOCH_RSI_MOM", name="Stochastic RSI Momentum Cross", short_name="StochRSI",
        category="Oscillator", color="#854D0E", regime_mode="hybrid",
        rr_tp1=0.95, rr_tp2=2.1, be_r=0.80, tp1_frac=0.70, max_fee_r=0.13,
        description="Stochastic RSI %K/%D crossover out of extreme zones aligned with EMA 50.",
    ),
    "CHANDELIER_RIDER": StrategyMeta(
        id="CHANDELIER_RIDER", name="ATR Chandelier Trend Rider", short_name="Chandelier",
        category="Volatility Trend", color="#15803D", regime_mode="trend",
        rr_tp1=1.1, rr_tp2=2.7, be_r=0.90, tp1_frac=0.60, max_fee_r=0.14,
        description="22-bar ATR Chandelier flip confirmed by EMA 50 slope and volume.",
    ),
}

EXTRA_STRATEGY_IDS = [k for k in STRATEGY_CATALOG if k != "ICT_SMC_ML"]

ML_FEATURE_COLS = [
    "rsi", "atr_pct", "adx", "trend_dist_atr", "body_ratio",
    "vol_ratio", "daily_bias", "zscore", "hour_utc", "is_daily_flag",
]


def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False, min_periods=span).mean()


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()],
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
    final_upper, final_lower = upper.copy(), lower.copy()
    for i in range(1, n):
        final_upper[i] = upper[i] if (upper[i] < final_upper[i - 1] or close[i - 1] > final_upper[i - 1]) else final_upper[i - 1]
        final_lower[i] = lower[i] if (lower[i] > final_lower[i - 1] or close[i - 1] < final_lower[i - 1]) else final_lower[i - 1]
        prev_d = direction[i - 1]
        if prev_d == -1 and close[i] > final_upper[i]:
            direction[i] = 1
        elif prev_d == 1 and close[i] < final_lower[i]:
            direction[i] = -1
        else:
            direction[i] = prev_d
    return pd.Series(direction, index=df.index)


def compute_shared_indicators(df_exec: pd.DataFrame, df_1d: pd.DataFrame, is_daily: bool = False) -> pd.DataFrame:
    out = pd.DataFrame(index=df_exec.index)
    o, h, l, c, v = df_exec["open"], df_exec["high"], df_exec["low"], df_exec["close"], df_exec["volume"]
    out["open"], out["high"], out["low"], out["close"], out["volume"] = o, h, l, c, v
    out["ema20"], out["ema50"], out["ema200"] = _ema(c, 20), _ema(c, 50), _ema(c, 200)
    out["atr"] = _atr(df_exec, 14)
    out["atr_pct"] = (out["atr"] / c.replace(0.0, np.nan)).fillna(0.01)
    out["atr_ma"] = out["atr"].rolling(50, min_periods=20).mean()
    out["adx"] = _adx(df_exec, 14)
    out["rsi"], out["rsi2"] = _rsi(c, 14), _rsi(c, 2)
    out["daily_bias"] = _daily_trend_bias(df_exec, df_1d, is_daily=is_daily)
    out["hour_utc"] = df_exec.index.hour if hasattr(df_exec.index, "hour") else 12
    out["trend_dist_atr"] = ((c - out["ema50"]) / out["atr"].replace(0.0, np.nan)).fillna(0.0).clip(-10, 10)
    out["body_ratio"] = ((c - o).abs() / (h - l).replace(0.0, np.nan)).fillna(0.5).clip(0, 1)
    out["vol_ratio"] = (v / v.rolling(20, min_periods=5).mean().replace(0.0, np.nan)).fillna(1.0).clip(0.1, 10.0)
    out["is_daily_flag"] = 1.0 if is_daily else 0.0

    bb_mid = c.rolling(20, min_periods=20).mean()
    bb_std = c.rolling(20, min_periods=20).std(ddof=0)
    out["bb_mid"], out["bb_up"], out["bb_dn"] = bb_mid, bb_mid + 2.0 * bb_std, bb_mid - 2.0 * bb_std

    kc_mid, kc_atr = _ema(c, 20), _atr(df_exec, 20)
    out["kc_mid"], out["kc_up"], out["kc_dn"] = kc_mid, kc_mid + 1.5 * kc_atr, kc_mid - 1.5 * kc_atr
    out["squeeze_on"] = (out["bb_dn"] > out["kc_dn"]) & (out["bb_up"] < out["kc_up"])
    out["squeeze_mom"] = c - ((h.rolling(20).max() + l.rolling(20).min()) * 0.5 + bb_mid) * 0.5

    out["dc_high"] = h.shift(1).rolling(20, min_periods=20).max()
    out["dc_low"] = l.shift(1).rolling(20, min_periods=20).min()
    out["orb_high"] = h.shift(1).rolling(6, min_periods=6).max()
    out["orb_low"] = l.shift(1).rolling(6, min_periods=6).min()
    out["orb_mid_range"] = (out["orb_high"] - out["orb_low"]) / out["atr"].replace(0.0, np.nan)

    macd_line = _ema(c, 12) - _ema(c, 26)
    out["macd_hist"] = macd_line - macd_line.ewm(span=9, adjust=False, min_periods=9).mean()
    out["st_dir"] = _supertrend_direction(df_exec, period=10, mult=3.0)

    tp = (h + l + c) / 3.0
    v_eff = v.where(v > 0, 1.0)
    out["vwap24"] = (tp * v_eff).rolling(24, min_periods=12).sum() / v_eff.rolling(24, min_periods=12).sum()

    out["sw_high"] = h.shift(1).rolling(30, min_periods=20).max()
    out["sw_low"] = l.shift(1).rolling(30, min_periods=20).min()
    out["piv15_high"] = h.shift(1).rolling(15, min_periods=10).max()
    out["piv15_low"] = l.shift(1).rolling(15, min_periods=10).min()

    tenkan = (h.rolling(9, min_periods=9).max() + l.rolling(9, min_periods=9).min()) * 0.5
    kijun = (h.rolling(26, min_periods=26).max() + l.rolling(26, min_periods=26).min()) * 0.5
    span_a = ((tenkan + kijun) * 0.5).shift(26)
    span_b = ((h.rolling(52, min_periods=52).max() + l.rolling(52, min_periods=52).min()) * 0.5).shift(26)
    out["tenkan"], out["kijun"] = tenkan, kijun
    out["kumo_top"] = pd.concat([span_a, span_b], axis=1).max(axis=1)
    out["kumo_bot"] = pd.concat([span_a, span_b], axis=1).min(axis=1)

    z_mean = c.rolling(48, min_periods=24).mean()
    z_std = c.rolling(48, min_periods=24).std(ddof=0).replace(0.0, np.nan)
    out["zscore"] = ((c - z_mean) / z_std).fillna(0.0).clip(-6.0, 6.0)

    r_lo, r_hi = out["rsi"].rolling(14, min_periods=14).min(), out["rsi"].rolling(14, min_periods=14).max()
    stoch_raw = ((out["rsi"] - r_lo) / (r_hi - r_lo).replace(0.0, np.nan) * 100.0).fillna(50.0)
    out["srsi_k"] = stoch_raw.rolling(3, min_periods=2).mean().fillna(50.0)
    out["srsi_d"] = out["srsi_k"].rolling(3, min_periods=2).mean().fillna(50.0)

    atr22 = _atr(df_exec, 22)
    out["chand_long"] = h.shift(1).rolling(22, min_periods=22).max() - 3.0 * atr22.shift(1)
    out["chand_short"] = l.shift(1).rolling(22, min_periods=22).min() + 3.0 * atr22.shift(1)
    return out


def _cooldown_filter(sig: np.ndarray, min_gap: int = 8) -> np.ndarray:
    out = np.zeros_like(sig)
    last_i = -min_gap - 1
    for i in range(len(sig)):
        if sig[i] != 0 and (i - last_i) >= min_gap:
            out[i] = sig[i]
            last_i = i
    return out


def generate_strategy_signals(
    strategy_id: str,
    ind: pd.DataFrame,
    min_gap: int = 8,
    market: str = "US",
    regime_routing: bool = True,
) -> pd.DataFrame:
    meta = STRATEGY_CATALOG[strategy_id]
    c, o, h, l = ind["close"], ind["open"], ind["high"], ind["low"]
    atr = ind["atr"].replace(0.0, np.nan)
    bias = ind["daily_bias"]
    adx = ind["adx"]
    vol_exp = ind["atr"] >= (ind["atr_ma"].fillna(ind["atr"]) * 0.88)

    raw = np.zeros(len(ind), dtype=np.int8)
    conf = np.full(len(ind), 0.55, dtype=float)
    sl_mult = 2.05 if market == "CRYPTO" else 1.60
    sl_dist = (atr * sl_mult).fillna(c * (0.018 if market == "CRYPTO" else 0.012))

    if strategy_id == "SMC_OB_BOS":
        bos_bull = (c > ind["piv15_high"]).rolling(6, min_periods=1).max().shift(1).fillna(0) > 0
        bos_bear = (c < ind["piv15_low"]).rolling(6, min_periods=1).max().shift(1).fillna(0) > 0
        bull = (bias >= 0) & bos_bull & (l <= ind["ema20"]) & (c > o) & (c > ind["ema20"]) & (ind["body_ratio"] >= 0.45) & (ind["rsi"] < 68)
        bear = (bias <= 0) & bos_bear & (h >= ind["ema20"]) & (c < o) & (c < ind["ema20"]) & (ind["body_ratio"] >= 0.45) & (ind["rsi"] > 32)
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        conf = np.where((bias == raw) & (raw != 0), 0.65, 0.57)
    elif strategy_id == "EMA_PULLBACK":
        bull = (bias >= 0) & (ind["ema20"] > ind["ema50"]) & (l <= ind["ema20"] * 1.0015) & (c > ind["ema20"]) & (c > o) & (ind["rsi"] > 45) & (ind["rsi"] < 66) & (ind["body_ratio"] > 0.35)
        bear = (bias <= 0) & (ind["ema20"] < ind["ema50"]) & (h >= ind["ema20"] * 0.9985) & (c < ind["ema20"]) & (c < o) & (ind["rsi"] < 55) & (ind["rsi"] > 34) & (ind["body_ratio"] > 0.35)
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        conf = np.where((bias == raw) & (raw != 0), 0.62, 0.54)
    elif strategy_id == "FIBO_GOLDEN_POCKET":
        rng = (ind["sw_high"] - ind["sw_low"]).replace(0.0, np.nan)
        bull_hi, bull_lo = ind["sw_high"] - 0.58 * rng, ind["sw_high"] - 0.70 * rng
        bear_lo, bear_hi = ind["sw_low"] + 0.58 * rng, ind["sw_low"] + 0.70 * rng
        bull = (bias >= 0) & (ind["ema50"] > ind["ema200"]) & (l <= bull_hi) & (l >= bull_lo) & (c > o) & (c > bull_hi)
        bear = (bias <= 0) & (ind["ema50"] < ind["ema200"]) & (h >= bear_lo) & (h <= bear_hi) & (c < o) & (c < bear_lo)
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        sl_dist = (atr * (2.15 if market == "CRYPTO" else 1.65)).fillna(c * 0.013)
        conf = np.where((bias == raw) & (raw != 0), 0.63, 0.56)
    elif strategy_id == "BB_RSI_REVERT":
        prev_l, prev_h, prev_rsi = l.shift(1), h.shift(1), ind["rsi"].shift(1)
        bull = ((prev_l <= ind["bb_dn"].shift(1)) | (l <= ind["bb_dn"])) & (prev_rsi < 32) & (ind["rsi"] > prev_rsi) & (c > o)
        bear = ((prev_h >= ind["bb_up"].shift(1)) | (h >= ind["bb_up"])) & (prev_rsi > 68) & (ind["rsi"] < prev_rsi) & (c < o)
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        sl_dist = (atr * (1.90 if market == "CRYPTO" else 1.45)).fillna(c * 0.011)
        conf = np.where(np.abs(ind["rsi"] - 50) > 19, 0.61, 0.54)
    elif strategy_id == "ORB_DONCHIAN":
        bull = (bias >= 0) & vol_exp & (c > ind["dc_high"]) & (c.shift(1) <= ind["dc_high"])
        bear = (bias <= 0) & vol_exp & (c < ind["dc_low"]) & (c.shift(1) >= ind["dc_low"])
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        sl_dist = (atr * (2.25 if market == "CRYPTO" else 1.80)).fillna(c * 0.014)
        conf = np.where((bias == raw) & (raw != 0), 0.62, 0.55)
    elif strategy_id == "MACD_SUPERTREND":
        mh, mh_prev, st = ind["macd_hist"], ind["macd_hist"].shift(1), ind["st_dir"]
        bull_trig = (st == 1) & ((st.shift(1) == -1) | ((mh > 0) & (mh_prev <= 0)))
        bear_trig = (st == -1) & ((st.shift(1) == 1) | ((mh < 0) & (mh_prev >= 0)))
        bull, bear = (bias >= 0) & bull_trig & (mh > mh_prev), (bias <= 0) & bear_trig & (mh < mh_prev)
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        sl_dist = (atr * (2.15 if market == "CRYPTO" else 1.70)).fillna(c * 0.013)
        conf = np.where((bias == raw) & (raw != 0), 0.61, 0.54)
    elif strategy_id == "VWAP_ENGULF":
        prev_o, prev_c, vwap = o.shift(1), c.shift(1), ind["vwap24"]
        bull_eng = (prev_c < prev_o) & (c > o) & (c >= prev_o) & (o <= prev_c)
        bear_eng = (prev_c > prev_o) & (c < o) & (c <= prev_o) & (o >= prev_c)
        bull, bear = (bias >= 0) & bull_eng & (l <= vwap * 1.003) & (c >= vwap * 0.998), (bias <= 0) & bear_eng & (h >= vwap * 0.997) & (c <= vwap * 1.002)
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        sl_dist = (atr * (1.95 if market == "CRYPTO" else 1.50)).fillna(c * 0.011)
        conf = np.where((bias == raw) & (raw != 0), 0.60, 0.53)
    elif strategy_id == "TTM_SQUEEZE":
        release = ind["squeeze_on"].shift(1).fillna(False).astype(bool) & (~ind["squeeze_on"].fillna(False).astype(bool))
        mom = ind["squeeze_mom"]
        bull, bear = (bias >= 0) & release & (mom > 0) & (mom > mom.shift(1)), (bias <= 0) & release & (mom < 0) & (mom < mom.shift(1))
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        sl_dist = (atr * (2.20 if market == "CRYPTO" else 1.75)).fillna(c * 0.014)
        conf = np.where((bias == raw) & (raw != 0), 0.64, 0.56)
    elif strategy_id == "ICHIMOKU_CLOUD":
        tk_up = (ind["tenkan"] > ind["kijun"]) & (ind["tenkan"].shift(1) <= ind["kijun"].shift(1))
        tk_dn = (ind["tenkan"] < ind["kijun"]) & (ind["tenkan"].shift(1) >= ind["kijun"].shift(1))
        bull, bear = (bias >= 0) & (c > ind["kumo_top"]) & tk_up, (bias <= 0) & (c < ind["kumo_bot"]) & tk_dn
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        sl_dist = (atr * (2.30 if market == "CRYPTO" else 1.85)).fillna(c * 0.015)
        conf = np.where((bias == raw) & (raw != 0), 0.63, 0.55)
    elif strategy_id == "RSI2_CONNORS":
        bull = (bias == 1) & (c > ind["ema200"]) & (ind["rsi2"].shift(1) < 12) & (ind["rsi2"] > ind["rsi2"].shift(1)) & (c > o)
        bear = (bias == -1) & (c < ind["ema200"]) & (ind["rsi2"].shift(1) > 88) & (ind["rsi2"] < ind["rsi2"].shift(1)) & (c < o)
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        conf = np.where((bias == raw) & (raw != 0), 0.63, 0.55)
    elif strategy_id == "SESSION_ORB":
        compact = (ind["orb_mid_range"] >= 0.8) & (ind["orb_mid_range"] <= 3.6)
        bull = (bias >= 0) & compact & vol_exp & (c > ind["orb_high"]) & (c.shift(1) <= ind["orb_high"])
        bear = (bias <= 0) & compact & vol_exp & (c < ind["orb_low"]) & (c.shift(1) >= ind["orb_low"])
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        sl_dist = (atr * (2.10 if market == "CRYPTO" else 1.65)).fillna(c * 0.013)
        conf = np.where((bias == raw) & (raw != 0), 0.61, 0.54)
    elif strategy_id == "ZSCORE_REV":
        z, zp = ind["zscore"], ind["zscore"].shift(1)
        raw = np.where((zp <= -2.15) & (z > zp) & (c > o), 1, np.where((zp >= 2.15) & (z < zp) & (c < o), -1, 0))
        conf = np.where(np.abs(zp) >= 2.6, 0.63, 0.55)
    elif strategy_id == "KELTNER_TREND":
        bull = (bias >= 0) & (adx >= 22.0) & (ind["ema20"] > ind["ema50"]) & (l <= ind["kc_mid"]) & (c > ind["kc_mid"]) & (c > o) & (ind["macd_hist"] > 0)
        bear = (bias <= 0) & (adx >= 22.0) & (ind["ema20"] < ind["ema50"]) & (h >= ind["kc_mid"]) & (c < ind["kc_mid"]) & (c < o) & (ind["macd_hist"] < 0)
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        conf = np.where(adx >= 28.0, 0.64, 0.56)
    elif strategy_id == "STOCH_RSI_MOM":
        k, d_line = ind["srsi_k"], ind["srsi_d"]
        bull = (bias >= 0) & (c > ind["ema50"]) & (k > d_line) & (k.shift(1) <= d_line.shift(1)) & (k.shift(1) < 24.0) & (c > o)
        bear = (bias <= 0) & (c < ind["ema50"]) & (k < d_line) & (k.shift(1) >= d_line.shift(1)) & (k.shift(1) > 76.0) & (c < o)
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        conf = np.where((bias == raw) & (raw != 0), 0.62, 0.54)
    elif strategy_id == "CHANDELIER_RIDER":
        flip_up = (c > ind["chand_short"]) & (c.shift(1) <= ind["chand_short"].shift(1))
        flip_dn = (c < ind["chand_long"]) & (c.shift(1) >= ind["chand_long"].shift(1))
        bull = (bias >= 0) & flip_up & (ind["ema50"] > ind["ema50"].shift(3)) & (ind["vol_ratio"] >= 0.95)
        bear = (bias <= 0) & flip_dn & (ind["ema50"] < ind["ema50"].shift(3)) & (ind["vol_ratio"] >= 0.95)
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        sl_dist = (atr * (2.30 if market == "CRYPTO" else 1.85)).fillna(c * 0.015)
        conf = np.where(ind["vol_ratio"] >= 1.3, 0.64, 0.56)

    # Regime routing: avoid fading strong trends or chasing trend breakouts in dead chop
    if regime_routing:
        if meta.regime_mode == "trend":
            ok_regime = (adx >= 18.0) & vol_exp
        elif meta.regime_mode == "revert":
            ok_regime = (adx <= 32.0)
        else:
            ok_regime = pd.Series(True, index=ind.index)
        raw = np.where(ok_regime.to_numpy(), raw, 0)

    filtered = _cooldown_filter(raw.astype(np.int8), min_gap=min_gap)
    entry = c.to_numpy(dtype=float)
    risk = np.maximum(sl_dist.to_numpy(dtype=float), np.maximum(entry * 0.0020, 1e-6))
    sl = np.where(filtered == 1, entry - risk, np.where(filtered == -1, entry + risk, np.nan))
    tp2 = np.where(filtered == 1, entry + risk * meta.rr_tp2, np.where(filtered == -1, entry - risk * meta.rr_tp2, np.nan))

    return pd.DataFrame(
        {
            "open": o, "high": h, "low": l, "close": c,
            "signal": filtered,
            "limit_entry": np.where(filtered != 0, entry, np.nan),
            "stop_loss": sl, "tp2_target": tp2, "confidence": conf,
            "rsi": ind["rsi"], "atr_pct": ind["atr_pct"], "adx": ind["adx"],
            "trend_dist_atr": ind["trend_dist_atr"], "body_ratio": ind["body_ratio"],
            "vol_ratio": ind["vol_ratio"], "daily_bias": ind["daily_bias"],
            "zscore": ind["zscore"], "hour_utc": ind["hour_utc"], "is_daily_flag": ind["is_daily_flag"],
        },
        index=ind.index,
    )


def backtest_strategy_on_symbol(
    sig_df: pd.DataFrame, meta: StrategyMeta, market: str,
    slippage_bps: float = 1.5, fee_bps: float = 2.0, fixed_fee_inr: float = 0.0,
    risk_inr: float = 750.0, max_hold_bars: int = 42,
    use_limit_entry: Optional[bool] = None, limit_wait_bars: Optional[int] = None,
    symbol: str = "", enforce_fee_gate: bool = True,
) -> List[Dict[str, Any]]:
    if sig_df is None or sig_df.empty or "signal" not in sig_df.columns:
        return []

    use_lim = meta.use_limit if use_limit_entry is None else use_limit_entry
    wait_b = meta.limit_wait_bars if limit_wait_bars is None else limit_wait_bars
    sigs = sig_df["signal"].to_numpy()
    highs, lows, closes = sig_df["high"].to_numpy(dtype=float), sig_df["low"].to_numpy(dtype=float), sig_df["close"].to_numpy(dtype=float)
    entries = sig_df["limit_entry"].to_numpy(dtype=float) if "limit_entry" in sig_df.columns else closes
    sls, tps, idx = sig_df["stop_loss"].to_numpy(dtype=float), sig_df["tp2_target"].to_numpy(dtype=float), sig_df.index
    feat_arrays = {col: sig_df[col].to_numpy(dtype=float) if col in sig_df.columns else np.zeros(len(sig_df), dtype=float) for col in ML_FEATURE_COLS}

    n = len(sig_df)
    trades: List[Dict[str, Any]] = []
    leg_bps = (slippage_bps + fee_bps) / 10_000.0
    i = min(200, max(0, n // 4))

    while i < n - 2:
        d = int(sigs[i])
        if d == 0:
            i += 1
            continue
        entry, init_sl, tp2_px = float(entries[i]), float(sls[i]), float(tps[i])
        risk = abs(entry - init_sl)
        if not np.isfinite(entry) or not np.isfinite(risk) or not np.isfinite(tp2_px) or risk <= 0:
            i += 1
            continue

        qty = risk_inr / risk
        roundtrip_fee_inr = (entry * qty * leg_bps + fixed_fee_inr) * 2.0
        fee_r = roundtrip_fee_inr / max(risk_inr, 1.0)
        if enforce_fee_gate and fee_r > meta.max_fee_r:
            i += 1
            continue

        fill_i = i
        if use_lim:
            filled = False
            for w in range(i + 1, min(i + wait_b + 1, n - 1)):
                if (d == 1 and lows[w] <= init_sl) or (d == -1 and highs[w] >= init_sl):
                    break
                if (d == 1 and lows[w] <= entry) or (d == -1 and highs[w] >= entry):
                    fill_i, filled = w, True
                    break
            if not filled:
                i += 1
                continue

        be_px, tp1_px = entry + d * meta.be_r * risk, entry + d * meta.rr_tp1 * risk
        cur_sl, be_on, tp1_hit, realized_gross_r = init_sl, False, False, 0.0
        exit_i, reason = min(fill_i + max_hold_bars, n - 1), "TIME_EXIT"
        tp1_w, rem_w = meta.tp1_frac, 1.0 - meta.tp1_frac

        for j in range(fill_i + 1, min(fill_i + max_hold_bars + 1, n)):
            hi, lo = highs[j], lows[j]
            if (d == 1 and lo <= cur_sl) or (d == -1 and hi >= cur_sl):
                realized_gross_r += (d * (cur_sl - entry) / risk) * (rem_w if tp1_hit else 1.0)
                reason, exit_i = ("BE_STOP" if be_on else "STOP_LOSS"), j
                break
            if not be_on and ((d == 1 and hi >= be_px) or (d == -1 and lo <= be_px)):
                cur_sl, be_on = entry, True
            if not tp1_hit and ((d == 1 and hi >= tp1_px) or (d == -1 and lo <= tp1_px)):
                realized_gross_r += meta.rr_tp1 * tp1_w
                tp1_hit, cur_sl, be_on = True, entry, True
            if tp1_hit and ((d == 1 and hi >= tp2_px) or (d == -1 and lo <= tp2_px)):
                realized_gross_r += meta.rr_tp2 * rem_w
                reason, exit_i = "TP2_RUNNER", j
                break
        else:
            realized_gross_r += (d * (closes[exit_i] - entry) / risk) * (rem_w if tp1_hit else 1.0)

        net_r = realized_gross_r - fee_r
        trades.append({
            "symbol": symbol, "market": market,
            "entry_time": idx[i].isoformat(), "exit_time": idx[exit_i].isoformat(),
            "month": idx[exit_i].strftime("%Y-%m"), "direction": d,
            "gross_r": round(float(realized_gross_r), 4), "fee_r": round(float(fee_r), 4),
            "r_mult": round(float(net_r), 4), "win": bool(net_r > 0),
            "be_scratch": bool(reason == "BE_STOP" and not tp1_hit), "reason": reason,
            "feat": [float(feat_arrays[col][i]) if np.isfinite(feat_arrays[col][i]) else 0.0 for col in ML_FEATURE_COLS],
        })
        i = exit_i + 1
    return trades


def _make_ml_model() -> Any:
    try:
        import lightgbm as lgb
        return lgb.LGBMClassifier(
            n_estimators=140, learning_rate=0.04, max_depth=4, num_leaves=14,
            min_child_samples=25, subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1,
        )
    except Exception:
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=90, learning_rate=0.05, max_depth=4, min_samples_leaf=25, random_state=42)


def fit_strategy_ml_gate(
    trades_1h: List[Dict[str, Any]],
    extra_macro_trades: Optional[List[Dict[str, Any]]] = None,
    min_samples: int = 120,
) -> Tuple[Optional[Any], Optional[Dict[str, Any]]]:
    """Fits a live ML gatekeeper on 10Y Daily + 1H trades and returns (model, oof_report)."""
    valid_1h = [t for t in trades_1h if "feat" in t and len(t["feat"]) == len(ML_FEATURE_COLS)]
    valid_macro = [t for t in (extra_macro_trades or []) if "feat" in t and len(t["feat"]) == len(ML_FEATURE_COLS)]
    pool = sorted(valid_macro + valid_1h, key=lambda x: x["exit_time"])
    if len(pool) < min_samples:
        return None, None

    X = np.array([t["feat"] for t in pool], dtype=float)
    y = np.array([1 if t["win"] else 0 for t in pool], dtype=int)
    if len(np.unique(y)) < 2:
        return None, None

    live_model = _make_ml_model()
    live_model.fit(X, y)
    oof = evaluate_walk_forward_ml_filter(trades_1h, extra_macro_trades=extra_macro_trades)
    return live_model, oof


def predict_ml_prob(model: Optional[Any], bar: pd.Series, fallback: float = 0.56) -> float:
    if model is None:
        return float(fallback)
    try:
        vec = np.array([[float(bar.get(c, 0.0)) if np.isfinite(float(bar.get(c, 0.0))) else 0.0 for c in ML_FEATURE_COLS]], dtype=float)
        return float(model.predict_proba(vec)[0, 1])
    except Exception:
        return float(fallback)


def evaluate_walk_forward_ml_filter(
    trades_1h: List[Dict[str, Any]], extra_macro_trades: Optional[List[Dict[str, Any]]] = None, min_train_trades: int = 160,
) -> Optional[Dict[str, Any]]:
    valid_1h = [t for t in trades_1h if "feat" in t and len(t["feat"]) == len(ML_FEATURE_COLS)]
    if len(valid_1h) < 120:
        return None
    ordered_1h = sorted(valid_1h, key=lambda x: x["exit_time"])
    valid_macro = [t for t in (extra_macro_trades or []) if "feat" in t and len(t["feat"]) == len(ML_FEATURE_COLS)]
    n = len(ordered_1h)
    oof_probs = np.full(n, np.nan, dtype=float)
    test_start = max(min(min_train_trades, int(n * 0.5)), 60)
    block_size = max(40, (n - test_start) // 4)
    purge = 10

    for start in range(test_start, n, block_size):
        end = min(n, start + block_size)
        tr_end = max(0, start - purge)
        cutoff_iso = ordered_1h[tr_end]["exit_time"] if tr_end < n else ordered_1h[-1]["exit_time"]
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
        gp, gl = float(rs[rs > 0].sum()), float(abs(rs[rs < 0].sum()))
        cand = {
            "threshold": thr, "oof_approved": int(sel.sum()), "oof_evaluated": int(mask.sum()),
            "train_samples_total": int(len(valid_macro) + len(ordered_1h)),
            "win_rate_pct": round(float((rs > 0).mean() * 100.0), 1),
            "profit_factor": round(gp / gl, 2) if gl > 0 else (9.99 if gp > 0 else 0.0),
            "expectancy_r": round(float(rs.mean()), 3),
        }
        if best is None or cand["expectancy_r"] > best["expectancy_r"]:
            best = cand
    return best


def compute_ensemble_weights(items: List[Dict[str, Any]]) -> Dict[str, float]:
    """Allocates higher ensemble weights to positive fee-adjusted expectancy & PF strategies."""
    raw_w: Dict[str, float] = {}
    for s in items:
        sid = s["id"]
        bt = s.get("backtest") or {}
        exp_r = float(bt.get("expectancy_r", 0.0))
        pf = float(bt.get("profit_factor", 0.0))
        n = int(bt.get("total_trades", 0))
        if n < 25 or exp_r <= 0.0:
            raw_w[sid] = 0.0
        else:
            raw_w[sid] = max(0.0, exp_r * min(pf, 2.5) * min(1.0, n / 120.0))
    total = sum(raw_w.values())
    if total <= 0:
        eq = round(1.0 / max(1, len(items)), 4)
        return {s["id"]: eq for s in items}
    return {k: round(v / total, 4) for k, v in raw_w.items()}


def summarize_backtest_trades(trades: List[Dict[str, Any]], risk_pct: float = 0.0075, max_cohorts: int = 12) -> Dict[str, Any]:
    if not trades:
        return {
            "total_trades": 0, "win_rate_pct": 0.0, "non_loss_rate_pct": 0.0, "be_rate_pct": 0.0,
            "profit_factor": 0.0, "expectancy_r": 0.0, "avg_fee_r": 0.0, "net_return_pct": 0.0,
            "max_drawdown_pct": 0.0, "score": 0.0, "by_market": {}, "monthly_cohorts": [],
        }

    rs = np.array([t["r_mult"] for t in trades], dtype=float)
    fees = np.array([t.get("fee_r", 0.0) for t in trades], dtype=float)
    be_flags = np.array([1 if t.get("be_scratch") else 0 for t in trades], dtype=int)
    wr = float((rs > 0).mean() * 100.0)
    non_loss_pct = float(((rs > 0) | (be_flags == 1)).mean() * 100.0)
    be_pct = float((be_flags == 1).mean() * 100.0)
    gp, gl = float(rs[rs > 0].sum()), float(abs(rs[rs < 0].sum()))
    pf = round(gp / gl, 2) if gl > 0 else (9.99 if gp > 0 else 0.0)
    exp_r = float(rs.mean())

    eq = peak = 1.0
    max_dd = 0.0
    for r in rs:
        eq *= max(0.25, 1.0 + r * risk_pct)
        peak = max(peak, eq)
        max_dd = max(max_dd, (peak - eq) / peak)

    sample_factor = min(1.0, len(rs) / 140.0)
    raw_score = wr * 0.42 + min(pf, 3.0) * 18.0 + max(exp_r, -0.5) * 32.0 - max_dd * 18.0
    score = round(max(0.0, raw_score * (0.62 + 0.38 * sample_factor)), 1)

    by_market: Dict[str, Dict[str, Any]] = {}
    for mkt in sorted({t["market"] for t in trades}):
        mrs = np.array([t["r_mult"] for t in trades if t["market"] == mkt], dtype=float)
        mgp, mgl = float(mrs[mrs > 0].sum()), float(abs(mrs[mrs < 0].sum()))
        by_market[mkt] = {
            "trades": len(mrs), "win_rate_pct": round(float((mrs > 0).mean() * 100.0), 1),
            "profit_factor": round(mgp / mgl, 2) if mgl > 0 else (9.99 if mgp > 0 else 0.0),
            "expectancy_r": round(float(mrs.mean()), 3),
        }

    months = sorted({t["month"] for t in trades})[-max_cohorts:]
    cohorts = [
        {
            "month": mo,
            "trades": int(len([t for t in trades if t["month"] == mo])),
            "win_rate_pct": round(float((np.array([t["r_mult"] for t in trades if t["month"] == mo]) > 0).mean() * 100.0), 1),
            "sum_r": round(float(np.array([t["r_mult"] for t in trades if t["month"] == mo]).sum()), 2),
        }
        for mo in months
    ]

    return {
        "total_trades": int(len(rs)), "win_rate_pct": round(wr, 1),
        "non_loss_rate_pct": round(non_loss_pct, 1), "be_rate_pct": round(be_pct, 1),
        "profit_factor": pf, "expectancy_r": round(exp_r, 3), "avg_fee_r": round(float(fees.mean()), 3),
        "net_return_pct": round((eq - 1.0) * 100.0, 2), "max_drawdown_pct": round(max_dd * 100.0, 2),
        "score": score, "by_market": by_market, "monthly_cohorts": cohorts,
    }
