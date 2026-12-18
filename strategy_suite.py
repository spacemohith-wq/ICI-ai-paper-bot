"""Multi-strategy quantitative engine & zero-lookahead 2-year walk-forward evaluator.

Produces standardized signals & backtest leaderboards for 6 additional strategies
so every strategy runs side-by-side with ICT Sweep + IFVG + LightGBM (7 total).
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
    be_r: float = 0.6


STRATEGY_CATALOG: Dict[str, StrategyMeta] = {
    "ICT_SMC_ML": StrategyMeta(
        id="ICT_SMC_ML",
        name="ICT Sweep + IFVG + LightGBM",
        short_name="ICT + ML",
        category="Smart Money / AI",
        description="1H fractal liquidity sweep + displacement + IFVG/FVG retracement filtered by walk-forward LightGBM.",
        color="#8B6BFF",
        rr_tp1=0.95,
        rr_tp2=2.2,
        be_r=0.55,
    ),
    "EMA_PULLBACK": StrategyMeta(
        id="EMA_PULLBACK",
        name="20/50 EMA Trend Pullback",
        short_name="EMA Pullback",
        category="Trend Following",
        description="Pullback to the 20 EMA inside an established 50/200 EMA trend with rejection candle confirmation.",
        color="#38BDF8",
        rr_tp1=1.0,
        rr_tp2=2.2,
        be_r=0.6,
    ),
    "FIBO_GOLDEN_POCKET": StrategyMeta(
        id="FIBO_GOLDEN_POCKET",
        name="Fib 0.618–0.65 Golden Pocket",
        short_name="Fib Pocket",
        category="Structure Retrace",
        description="Impulse swing retracement into the 0.618–0.65 Golden Pocket aligned with EMA 50 trend.",
        color="#C5F56B",
        rr_tp1=1.0,
        rr_tp2=2.4,
        be_r=0.6,
    ),
    "BB_RSI_REVERT": StrategyMeta(
        id="BB_RSI_REVERT",
        name="Bollinger + RSI Mean Reversion",
        short_name="BB + RSI",
        category="Mean Reversion",
        description="Fade extreme outer Bollinger Band closes when RSI(14) turns back from oversold (<32) or overbought (>68).",
        color="#F472B6",
        rr_tp1=0.9,
        rr_tp2=1.8,
        be_r=0.5,
    ),
    "ORB_DONCHIAN": StrategyMeta(
        id="ORB_DONCHIAN",
        name="Donchian 20-Bar Breakout",
        short_name="Donchian BO",
        category="Breakout",
        description="Breakout beyond 20-bar high/low with expanding ATR volatility and Daily 200 EMA bias.",
        color="#FBBF24",
        rr_tp1=1.1,
        rr_tp2=2.6,
        be_r=0.65,
    ),
    "MACD_SUPERTREND": StrategyMeta(
        id="MACD_SUPERTREND",
        name="MACD + SuperTrend Momentum",
        short_name="SuperTrend",
        category="Momentum",
        description="ATR SuperTrend(10, 3.0) direction confirmed by MACD histogram slope and trend alignment.",
        color="#34D399",
        rr_tp1=1.0,
        rr_tp2=2.3,
        be_r=0.6,
    ),
    "VWAP_ENGULF": StrategyMeta(
        id="VWAP_ENGULF",
        name="Session VWAP + Engulfing",
        short_name="VWAP Engulf",
        category="Order Flow",
        description="Bullish/bearish engulfing candle rejecting or reclaiming rolling 24-bar VWAP inside trend bias.",
        color="#A78BFA",
        rr_tp1=0.95,
        rr_tp2=2.0,
        be_r=0.55,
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


def _daily_trend_bias(df_1h: pd.DataFrame, df_1d: pd.DataFrame) -> pd.Series:
    """Strictly causal Daily 200 EMA bias shifted by 1 completed day."""
    d_close = df_1d["close"]
    d_ema200 = _ema(d_close, 200)
    bias_1d = np.where(d_close > d_ema200, 1, np.where(d_close < d_ema200, -1, 0))
    s_bias = pd.Series(bias_1d, index=df_1d.index).shift(1)
    return s_bias.reindex(df_1h.index, method="ffill").fillna(0).astype(int)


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


def compute_shared_indicators(df_1h: pd.DataFrame, df_1d: pd.DataFrame) -> pd.DataFrame:
    """Computes indicators once per instrument to keep hourly scans fast."""
    out = pd.DataFrame(index=df_1h.index)
    o, h, l, c, v = df_1h["open"], df_1h["high"], df_1h["low"], df_1h["close"], df_1h["volume"]
    out["open"] = o
    out["high"] = h
    out["low"] = l
    out["close"] = c
    out["volume"] = v

    out["ema20"] = _ema(c, 20)
    out["ema50"] = _ema(c, 50)
    out["ema200"] = _ema(c, 200)
    out["atr"] = _atr(df_1h, 14)
    out["atr_ma"] = out["atr"].rolling(50, min_periods=20).mean()
    out["rsi"] = _rsi(c, 14)
    out["daily_bias"] = _daily_trend_bias(df_1h, df_1d)

    # Bollinger Bands (20, 2)
    bb_mid = c.rolling(20, min_periods=20).mean()
    bb_std = c.rolling(20, min_periods=20).std(ddof=0)
    out["bb_mid"] = bb_mid
    out["bb_up"] = bb_mid + 2.0 * bb_std
    out["bb_dn"] = bb_mid - 2.0 * bb_std

    # Donchian 20-bar (strictly prior bars)
    out["dc_high"] = h.shift(1).rolling(20, min_periods=20).max()
    out["dc_low"] = l.shift(1).rolling(20, min_periods=20).min()

    # MACD (12, 26, 9)
    macd_line = _ema(c, 12) - _ema(c, 26)
    macd_sig = macd_line.ewm(span=9, adjust=False, min_periods=9).mean()
    out["macd_hist"] = macd_line - macd_sig
    out["st_dir"] = _supertrend_direction(df_1h, period=10, mult=3.0)

    # Rolling 24-bar VWAP (works reliably even on forex where volume may be 0/flat)
    tp = (h + l + c) / 3.0
    v_eff = v.where(v > 0, 1.0)
    out["vwap24"] = (tp * v_eff).rolling(24, min_periods=12).sum() / v_eff.rolling(24, min_periods=12).sum()

    # Causal 30-bar swing high/low for Fibonacci Golden Pocket
    out["sw_high"] = h.shift(1).rolling(30, min_periods=20).max()
    out["sw_low"] = l.shift(1).rolling(30, min_periods=20).min()
    return out


def _cooldown_filter(sig: np.ndarray, min_gap: int = 6) -> np.ndarray:
    """Prevents firing duplicate signals back-to-back during the same swing."""
    out = np.zeros_like(sig)
    last_i = -min_gap - 1
    for i in range(len(sig)):
        if sig[i] != 0 and (i - last_i) >= min_gap:
            out[i] = sig[i]
            last_i = i
    return out


def generate_strategy_signals(strategy_id: str, ind: pd.DataFrame) -> pd.DataFrame:
    """Returns DataFrame indexed like `ind` with signal, limit_entry, stop_loss, tp2_target, confidence."""
    meta = STRATEGY_CATALOG[strategy_id]
    c = ind["close"]
    o = ind["open"]
    h = ind["high"]
    l = ind["low"]
    atr = ind["atr"].replace(0.0, np.nan)
    bias = ind["daily_bias"]

    raw = np.zeros(len(ind), dtype=np.int8)
    conf = np.full(len(ind), 0.56, dtype=float)
    sl_dist = (atr * 1.45).fillna(c * 0.01)

    if strategy_id == "EMA_PULLBACK":
        bull = (
            (bias >= 0)
            & (ind["ema20"] > ind["ema50"])
            & (l <= ind["ema20"] * 1.0015)
            & (c > ind["ema20"])
            & (c > o)
            & (ind["rsi"] > 44)
            & (ind["rsi"] < 68)
        )
        bear = (
            (bias <= 0)
            & (ind["ema20"] < ind["ema50"])
            & (h >= ind["ema20"] * 0.9985)
            & (c < ind["ema20"])
            & (c < o)
            & (ind["rsi"] < 56)
            & (ind["rsi"] > 32)
        )
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        sl_dist = (atr * 1.35).fillna(c * 0.01)
        conf = np.where((bias == raw) & (raw != 0), 0.64, 0.57)

    elif strategy_id == "FIBO_GOLDEN_POCKET":
        rng = (ind["sw_high"] - ind["sw_low"]).replace(0.0, np.nan)
        # Bullish retracement into 0.618-0.65 off the swing high
        bull_gp_hi = ind["sw_high"] - 0.58 * rng
        bull_gp_lo = ind["sw_high"] - 0.70 * rng
        bull = (
            (bias >= 0)
            & (ind["ema50"] > ind["ema200"])
            & (l <= bull_gp_hi)
            & (l >= bull_gp_lo)
            & (c > o)
            & (c > bull_gp_hi)
        )
        # Bearish retracement into 0.618-0.65 off the swing low
        bear_gp_lo = ind["sw_low"] + 0.58 * rng
        bear_gp_hi = ind["sw_low"] + 0.70 * rng
        bear = (
            (bias <= 0)
            & (ind["ema50"] < ind["ema200"])
            & (h >= bear_gp_lo)
            & (h <= bear_gp_hi)
            & (c < o)
            & (c < bear_gp_lo)
        )
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        sl_dist = (atr * 1.50).fillna(c * 0.012)
        conf = np.where((bias == raw) & (raw != 0), 0.65, 0.58)

    elif strategy_id == "BB_RSI_REVERT":
        prev_l = l.shift(1)
        prev_h = h.shift(1)
        prev_rsi = ind["rsi"].shift(1)
        bull = ((prev_l <= ind["bb_dn"].shift(1)) | (l <= ind["bb_dn"])) & (prev_rsi < 33) & (ind["rsi"] > prev_rsi) & (c > o)
        bear = ((prev_h >= ind["bb_up"].shift(1)) | (h >= ind["bb_up"])) & (prev_rsi > 67) & (ind["rsi"] < prev_rsi) & (c < o)
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        sl_dist = (atr * 1.25).fillna(c * 0.01)
        conf = np.where(np.abs(ind["rsi"] - 50) > 18, 0.61, 0.55)

    elif strategy_id == "ORB_DONCHIAN":
        vol_ok = ind["atr"] >= (ind["atr_ma"] * 0.92)
        bull = (bias >= 0) & vol_ok & (c > ind["dc_high"]) & (c.shift(1) <= ind["dc_high"])
        bear = (bias <= 0) & vol_ok & (c < ind["dc_low"]) & (c.shift(1) >= ind["dc_low"])
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        sl_dist = (atr * 1.65).fillna(c * 0.013)
        conf = np.where((bias == raw) & (raw != 0), 0.63, 0.56)

    elif strategy_id == "MACD_SUPERTREND":
        mh = ind["macd_hist"]
        mh_prev = mh.shift(1)
        st = ind["st_dir"]
        st_flip_bull = (st == 1) & ((st.shift(1) == -1) | ((mh > 0) & (mh_prev <= 0)))
        st_flip_bear = (st == -1) & ((st.shift(1) == 1) | ((mh < 0) & (mh_prev >= 0)))
        bull = (bias >= 0) & st_flip_bull & (mh > mh_prev)
        bear = (bias <= 0) & st_flip_bear & (mh < mh_prev)
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        sl_dist = (atr * 1.55).fillna(c * 0.012)
        conf = np.where((bias == raw) & (raw != 0), 0.62, 0.55)

    elif strategy_id == "VWAP_ENGULF":
        prev_o = o.shift(1)
        prev_c = c.shift(1)
        vwap = ind["vwap24"]
        bull_eng = (prev_c < prev_o) & (c > o) & (c >= prev_o) & (o <= prev_c)
        bear_eng = (prev_c > prev_o) & (c < o) & (c <= prev_o) & (o >= prev_c)
        bull = (bias >= 0) & bull_eng & (l <= vwap * 1.003) & (c >= vwap * 0.998)
        bear = (bias <= 0) & bear_eng & (h >= vwap * 0.997) & (c <= vwap * 1.002)
        raw = np.where(bull, 1, np.where(bear, -1, 0))
        sl_dist = (atr * 1.30).fillna(c * 0.01)
        conf = np.where((bias == raw) & (raw != 0), 0.61, 0.55)

    filtered = _cooldown_filter(raw.astype(np.int8), min_gap=6)
    entry = c.to_numpy(dtype=float)
    risk = np.maximum(sl_dist.to_numpy(dtype=float), np.maximum(entry * 0.0015, 1e-6))
    sl = np.where(filtered == 1, entry - risk, np.where(filtered == -1, entry + risk, np.nan))
    tp2 = np.where(
        filtered == 1,
        entry + risk * meta.rr_tp2,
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
        },
        index=ind.index,
    )


def backtest_strategy_on_symbol(
    sig_df: pd.DataFrame,
    meta: StrategyMeta,
    market: str,
    slippage_bps: float = 1.5,
    fee_bps: float = 2.0,
    max_hold_bars: int = 36,
) -> List[Dict[str, Any]]:
    """Fast strictly-causal 1H trade simulation returning closed trade dicts."""
    sigs = sig_df["signal"].to_numpy()
    highs = sig_df["high"].to_numpy(dtype=float)
    lows = sig_df["low"].to_numpy(dtype=float)
    closes = sig_df["close"].to_numpy(dtype=float)
    entries = sig_df["limit_entry"].to_numpy(dtype=float)
    sls = sig_df["stop_loss"].to_numpy(dtype=float)
    tps = sig_df["tp2_target"].to_numpy(dtype=float)
    idx = sig_df.index

    n = len(sig_df)
    trades: List[Dict[str, Any]] = []
    roundtrip_bps = (slippage_bps + fee_bps) * 2.0 / 10_000.0
    i = 200
    while i < n - 2:
        d = int(sigs[i])
        if d == 0:
            i += 1
            continue
        entry = entries[i]
        init_sl = sls[i]
        risk = abs(entry - init_sl)
        if not np.isfinite(entry) or not np.isfinite(risk) or risk <= 0:
            i += 1
            continue

        be_px = entry + d * meta.be_r * risk
        tp1_px = entry + d * meta.rr_tp1 * risk
        tp2_px = tps[i]
        cur_sl = init_sl
        be_on = False
        tp1_hit = False
        realized_r = 0.0
        exit_i = min(i + max_hold_bars, n - 1)
        reason = "TIME_EXIT"
        fee_r = (entry * roundtrip_bps) / risk

        for j in range(i + 1, min(i + max_hold_bars + 1, n)):
            hi, lo = highs[j], lows[j]
            # Conservative intrabar ordering: stop checked first
            if (d == 1 and lo <= cur_sl) or (d == -1 and hi >= cur_sl):
                rem_w = 0.25 if tp1_hit else 1.0
                rem_r = (d * (cur_sl - entry) / risk) * rem_w
                realized_r += rem_r - fee_r
                reason = "BE_STOP" if be_on else "STOP_LOSS"
                exit_i = j
                break
            if not be_on and ((d == 1 and hi >= be_px) or (d == -1 and lo <= be_px)):
                cur_sl = entry
                be_on = True
            if not tp1_hit and ((d == 1 and hi >= tp1_px) or (d == -1 and lo <= tp1_px)):
                realized_r += meta.rr_tp1 * 0.75
                tp1_hit = True
                cur_sl = entry
                be_on = True
            if tp1_hit and ((d == 1 and hi >= tp2_px) or (d == -1 and lo <= tp2_px)):
                realized_r += meta.rr_tp2 * 0.25 - fee_r
                reason = "TP2_RUNNER"
                exit_i = j
                break
        else:
            rem_w = 0.25 if tp1_hit else 1.0
            realized_r += (d * (closes[exit_i] - entry) / risk) * rem_w - fee_r

        trades.append(
            {
                "market": market,
                "exit_time": idx[exit_i].isoformat(),
                "month": idx[exit_i].strftime("%Y-%m"),
                "r_mult": round(float(realized_r), 4),
                "win": bool(realized_r > 0),
                "reason": reason,
            }
        )
        i = exit_i + 1
    return trades


def summarize_backtest_trades(trades: List[Dict[str, Any]], risk_pct: float = 0.0075) -> Dict[str, Any]:
    if not trades:
        return {
            "total_trades": 0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "expectancy_r": 0.0,
            "net_return_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "score": 0.0,
            "by_market": {},
            "monthly_cohorts": [],
        }

    rs = np.array([t["r_mult"] for t in trades], dtype=float)
    wins = rs[rs > 0]
    losses = rs[rs < 0]
    wr = float((rs > 0).mean() * 100.0)
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(abs(losses.sum())) if len(losses) else 0.0
    pf = round(gp / gl, 2) if gl > 0 else (9.99 if gp > 0 else 0.0)
    exp_r = float(rs.mean())

    # Compounded equity simulation
    eq = 1.0
    peak = 1.0
    max_dd = 0.0
    for r in rs:
        eq *= max(0.2, 1.0 + r * risk_pct)
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak
        if dd > max_dd:
            max_dd = dd

    # Composite quality score for ranking (favors WR, PF, positive expectancy & statistical sample)
    sample_factor = min(1.0, len(rs) / 120.0)
    score = round(max(0.0, (wr * 0.45 + min(pf, 3.0) * 18.0 + max(exp_r, -0.5) * 28.0) * (0.6 + 0.4 * sample_factor)), 1)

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

    # Last 6 monthly cohorts for Orbit Cohort Retention matrix
    months = sorted({t["month"] for t in trades})[-6:]
    cohorts = []
    for mo in months:
        mr = np.array([t["r_mult"] for t in trades if t["month"] == mo], dtype=float)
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
        "profit_factor": pf,
        "expectancy_r": round(exp_r, 3),
        "net_return_pct": round((eq - 1.0) * 100.0, 2),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "score": score,
        "by_market": by_market,
        "monthly_cohorts": cohorts,
    }
