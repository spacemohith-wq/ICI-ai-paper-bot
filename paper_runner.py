"""Global multi-market, multi-strategy 1H/4H/Daily cloud paper-trading runner.

Runs 7 strategies simultaneously (your existing ICT Sweep + IFVG + LightGBM engine
plus 6 quantitative strategies from strategy_suite.py) across 32 liquid instruments
spanning India NSE, US Equities/ETFs, Crypto (24/7), Forex (24/5), and Metals/Energy.
Exports compact real-time OHLC chart snapshots & strategy leaderboards to Cloud Firestore
(`bot_state/live`, `bot_state/charts`, `bot_state/strategies`) plus local JSON fallbacks.
"""
import csv
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from chart_snapshot import send_trade_chart
from feature_engine import CausalICTEngine, StrategyConfig
from firebase_sync import sync_to_firestore
from ml_filter import PooledWalkForwardGatekeeper
from strategy_suite import (
    EXTRA_STRATEGY_IDS,
    STRATEGY_CATALOG,
    backtest_strategy_on_symbol,
    compute_shared_indicators,
    generate_strategy_signals,
    summarize_backtest_trades,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("ICT_Global_Paper_Bot")

LEDGER_PATH = Path("paper_ledger.json")
TRADES_CSV_PATH = Path("trades.csv")
SCORECARD_PATH = Path("SCORECARD.md")
CHARTS_JSON_PATH = Path("charts_snapshot.json")
STRATEGIES_JSON_PATH = Path("strategies_snapshot.json")

# Catch-up & telemetry caps
MAX_MANAGE_CATCHUP_BARS = 24
MAX_SIGNAL_CATCHUP_BARS = 3
MAX_RECENT_SIGNALS = 36
CHART_BARS_EXPORT = 52
INITIAL_CAPITAL = 100000.0

# 32 liquid instruments across 5 global markets
MARKET_CONFIGS: Dict[str, Dict[str, Any]] = {
    "INDIA": {
        "symbols": [
            "RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "TCS.NS",
            "INFY.NS", "SBIN.NS", "LT.NS", "ITC.NS",
        ],
        "benchmark": "^NSEI",
        "tz": "Asia/Kolkata",
        "resample_offset": "15min",
        "killzone_start": "09:00",
        "killzone_end": "15:45",
        "slippage_bps": 1.5,
        "fee_bps": 2.0,
        "fixed_fee_inr": 20.0,
    },
    "US": {
        "symbols": [
            "AAPL", "MSFT", "NVDA", "AMZN", "META", "TSLA", "SPY", "QQQ",
        ],
        "benchmark": "^GSPC",
        "tz": "America/New_York",
        "resample_offset": "30min",
        "killzone_start": "09:30",
        "killzone_end": "16:00",
        "slippage_bps": 1.0,
        "fee_bps": 0.5,
        "fixed_fee_inr": 0.0,
    },
    "CRYPTO": {
        "symbols": [
            "BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD", "AVAX-USD",
        ],
        "benchmark": "BTC-USD",
        "tz": "UTC",
        "resample_offset": "0min",
        "killzone_start": "00:00",
        "killzone_end": "23:59",
        "slippage_bps": 2.0,
        "fee_bps": 4.0,
        "fixed_fee_inr": 0.0,
    },
    "FOREX": {
        "symbols": [
            "EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X", "USDCAD=X", "USDCHF=X",
        ],
        "benchmark": "EURUSD=X",
        "tz": "UTC",
        "resample_offset": "0min",
        "killzone_start": "00:00",
        "killzone_end": "23:59",
        "slippage_bps": 1.0,
        "fee_bps": 1.0,
        "fixed_fee_inr": 0.0,
    },
    "METALS": {
        "symbols": ["GC=F", "SI=F", "CL=F", "GLD"],
        "benchmark": "GC=F",
        "tz": "UTC",
        "resample_offset": "0min",
        "killzone_start": "00:00",
        "killzone_end": "23:59",
        "slippage_bps": 1.5,
        "fee_bps": 1.5,
        "fixed_fee_inr": 0.0,
    },
}


def send_telegram_alert(message: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return
    try:
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        requests.post(
            url,
            json={"chat_id": chat_id, "text": message, "parse_mode": "Markdown"},
            timeout=10,
        )
    except Exception as exc:
        logger.warning(f"Telegram alert failed: {exc}")


def _smart_round(val: float) -> float:
    if not np.isfinite(val):
        return 0.0
    av = abs(val)
    if av >= 1000:
        return round(float(val), 2)
    if av >= 10:
        return round(float(val), 3)
    return round(float(val), 5)


def _to_utc_timestamp(ts_val: Any) -> pd.Timestamp:
    ts = pd.Timestamp(ts_val)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _is_bar_already_checked(last_checked_iso: Optional[str], bar_ts: pd.Timestamp) -> bool:
    if not last_checked_iso:
        return False
    try:
        return _to_utc_timestamp(bar_ts) <= _to_utc_timestamp(last_checked_iso)
    except Exception:
        return last_checked_iso == bar_ts.isoformat()


def _clean_yf_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns={c: str(c).lower() for c in df.columns})
    required = ["open", "high", "low", "close", "volume"]
    for col in required:
        if col not in df.columns:
            return pd.DataFrame()
    df = df[required].dropna().copy()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    return df.sort_index()


def _is_last_1h_bar_still_forming(market: str, last_bar_utc: pd.Timestamp, now_utc: datetime) -> bool:
    age_seconds = (now_utc - last_bar_utc.to_pydatetime()).total_seconds()
    if age_seconds >= 3600:
        return False
    if market == "INDIA":
        now_ist = now_utc.astimezone(ZoneInfo("Asia/Kolkata"))
        bar_ist = last_bar_utc.tz_convert("Asia/Kolkata")
        if bar_ist.date() < now_ist.date():
            return False
        return not (now_ist.hour > 15 or (now_ist.hour == 15 and now_ist.minute >= 35))
    if market == "US":
        now_ny = now_utc.astimezone(ZoneInfo("America/New_York"))
        bar_ny = last_bar_utc.tz_convert("America/New_York")
        if bar_ny.date() < now_ny.date():
            return False
        return not (now_ny.hour > 16 or (now_ny.hour == 16 and now_ny.minute >= 5))
    return age_seconds < 3600


def _yf_download_with_retry(symbol: str, period: str, interval: str) -> pd.DataFrame:
    for attempt in range(2):
        try:
            raw = yf.download(symbol, period=period, interval=interval, progress=False, auto_adjust=True)
            cleaned = _clean_yf_dataframe(raw)
            if not cleaned.empty:
                return cleaned
        except Exception as exc:
            logger.warning(f"Download attempt {attempt + 1} failed for {symbol} ({interval}): {exc}")
        time.sleep(0.8 * (attempt + 1))
    return pd.DataFrame()


def fetch_1h_4h_and_daily(
    symbol: str, market: str, cfg: Dict[str, Any]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    time.sleep(0.12)  # Gentle throttle to avoid Yahoo Finance 429 limits
    df_1h = _yf_download_with_retry(symbol, "729d", "1h")
    df_1d = _yf_download_with_retry(symbol, "2y", "1d")
    if df_1h.empty or df_1d.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    now_utc = datetime.now(timezone.utc)
    if not df_1h.empty and _is_last_1h_bar_still_forming(market, df_1h.index[-1], now_utc):
        df_1h = df_1h.iloc[:-1]

    df_1h_local = df_1h.copy()
    df_1h_local.index = df_1h_local.index.tz_convert(cfg["tz"])
    df_4h = (
        df_1h_local.resample("4h", origin="start_day", offset=cfg["resample_offset"])
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna()
    )
    df_4h.index = df_4h.index.tz_convert("UTC")
    return df_1h, df_4h, df_1d


def calc_leg_fees(notional_inr: float, mkt_cfg: Dict[str, Any]) -> float:
    return (
        notional_inr * (mkt_cfg["slippage_bps"] / 10_000.0)
        + notional_inr * (mkt_cfg["fee_bps"] / 10_000.0)
        + mkt_cfg["fixed_fee_inr"]
    )


def append_trade_csv(record: dict) -> None:
    file_exists = TRADES_CSV_PATH.exists() and TRADES_CSV_PATH.stat().st_size > 0
    fieldnames = [
        "market", "symbol", "entry_time", "exit_time", "direction",
        "entry_price", "stop_loss", "tp1_price", "tp2_price", "qty",
        "gross_pnl", "fees", "net_pnl", "exit_reason", "r_multiple", "equity_after",
    ]
    with open(TRADES_CSV_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(record)


def _default_sub_portfolio() -> Dict[str, Any]:
    return {
        "initial_capital": INITIAL_CAPITAL,
        "equity": INITIAL_CAPITAL,
        "closed_trades": 0,
        "wins": 0,
        "gross_profit": 0.0,
        "gross_loss": 0.0,
        "open_positions": {},
        "pending_orders": {},
        "recent_trades": [],
    }


def load_ledger() -> dict:
    default_ledger = {
        "initial_capital": INITIAL_CAPITAL,
        "equity": INITIAL_CAPITAL,
        "risk_per_trade": 0.0075,
        "max_open_positions": 8,
        "pending_orders": {},
        "open_positions": {},
        "symbol_last_processed_bar": {},
        "recent_signals": [],
        "strategy_portfolios": {},
        "signal_funnel": {},
        "last_run_utc": None,
        "total_closed_trades": 0,
        "last_ml_summary": {},
        "watched_count": 32,
    }
    if not LEDGER_PATH.exists():
        return default_ledger
    with open(LEDGER_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    for k, v in default_ledger.items():
        data.setdefault(k, v)
    if data.get("max_open_positions", 6) < 8:
        data["max_open_positions"] = 8
    for sid in STRATEGY_CATALOG:
        data["strategy_portfolios"].setdefault(sid, _default_sub_portfolio())
    return data


def save_ledger(ledger: dict) -> None:
    ledger["last_run_utc"] = datetime.now(timezone.utc).isoformat()
    with open(LEDGER_PATH, "w", encoding="utf-8") as f:
        json.dump(ledger, f, indent=2)


def record_raw_signal(
    ledger: dict,
    strategy_id: str,
    symbol: str,
    market: str,
    bar_ts: pd.Timestamp,
    direction: int,
    ai_win_prob: float,
    threshold: float,
    status: str,
    entry: float,
    sl: float,
    tp2: float,
) -> None:
    signals = ledger.setdefault("recent_signals", [])
    ts_iso = bar_ts.isoformat()
    signals = [
        s for s in signals
        if not (s.get("strategy_id", "ICT_SMC_ML") == strategy_id and s.get("symbol") == symbol and s.get("bar_time") == ts_iso)
    ]
    signals.insert(
        0,
        {
            "strategy_id": strategy_id,
            "symbol": symbol,
            "market": market,
            "bar_time": ts_iso,
            "direction": int(direction),
            "ai_win_prob": round(float(ai_win_prob), 3),
            "threshold": round(float(threshold), 3),
            "status": status,
            "entry": _smart_round(entry),
            "sl": _smart_round(sl),
            "tp2": _smart_round(tp2),
        },
    )
    ledger["recent_signals"] = signals[:MAX_RECENT_SIGNALS]


def get_unseen_bars(sym: str, feat_df: pd.DataFrame, ledger: dict) -> pd.DataFrame:
    if feat_df.empty:
        return feat_df
    cursors = ledger.setdefault("symbol_last_processed_bar", {})
    last_iso = cursors.get(sym)
    if not last_iso:
        return feat_df.tail(MAX_SIGNAL_CATCHUP_BARS)
    try:
        last_ts = _to_utc_timestamp(last_iso)
        unseen = feat_df.loc[feat_df.index > last_ts]
        return unseen.tail(MAX_MANAGE_CATCHUP_BARS) if len(unseen) > MAX_MANAGE_CATCHUP_BARS else unseen
    except Exception:
        return feat_df.tail(MAX_SIGNAL_CATCHUP_BARS)


def update_positions_and_orders(
    symbol: str,
    market: str,
    mkt_cfg: Dict[str, Any],
    bar: pd.Series,
    bar_ts: pd.Timestamp,
    portfolio: dict,
    risk_per_trade: float,
    alerts: Optional[List[str]] = None,
    feat_df: Optional[pd.DataFrame] = None,
    write_csv: bool = False,
    be_r: float = 0.55,
    tp1_r: float = 0.95,
    tp1_frac: float = 0.80,
) -> Optional[dict]:
    """Generic causal bar processor shared by primary ICT ledger and every extra strategy sub-portfolio."""
    high = float(bar["high"])
    low = float(bar["low"])
    ts_str = bar_ts.isoformat()

    if symbol in portfolio["open_positions"]:
        pos = portfolio["open_positions"][symbol]
        if _is_bar_already_checked(pos.get("last_checked_bar"), bar_ts):
            return None
        pos["last_checked_bar"] = ts_str

        d = pos["direction"]
        entry = pos["entry"]
        risk = pos["initial_risk"]
        be_price = entry + (d * be_r * risk)
        tp1_price = entry + (d * tp1_r * risk)
        tp2_price = pos["tp2"]

        if not pos["be_activated"]:
            if (d == 1 and high >= be_price) or (d == -1 and low <= be_price):
                pos["sl"] = entry
                pos["be_activated"] = True
                if alerts is not None:
                    alerts.append(f"[{market}] Breakeven activated on {symbol} @ {entry:.4g}")

        sl = pos["sl"]
        sl_hit = (d == 1 and low <= sl) or (d == -1 and high >= sl)

        if sl_hit:
            rem_qty = pos["remaining_qty"]
            gross = d * (sl - entry) * rem_qty
            fees = calc_leg_fees(abs(sl * rem_qty), mkt_cfg)
            total_gross = pos["realized_gross"] + gross
            total_fees = pos["realized_fees"] + fees
            net = total_gross - total_fees
            portfolio["equity"] = round(portfolio["equity"] + net, 2)
            reason = "BE_STOP" if pos["be_activated"] else "STOP_LOSS"
            rec = {
                "market": market,
                "symbol": symbol,
                "entry_time": pos["entry_time"],
                "exit_time": ts_str,
                "direction": d,
                "entry_price": round(entry, 5),
                "stop_loss": round(pos["initial_sl"], 5),
                "tp1_price": round(tp1_price, 5),
                "tp2_price": round(tp2_price, 5),
                "qty": round(pos["total_qty"], 6),
                "gross_pnl": round(total_gross, 2),
                "fees": round(total_fees, 2),
                "net_pnl": round(net, 2),
                "exit_reason": reason,
                "r_multiple": round(net / pos["risk_dollars"], 3),
                "equity_after": portfolio["equity"],
            }
            if write_csv:
                append_trade_csv(rec)
            if alerts is not None:
                alerts.append(
                    f"[{market}] CLOSED {symbol} ({reason}) | Net: INR {net:+.2f} | Equity: INR {portfolio['equity']:,.2f}"
                )
            del portfolio["open_positions"][symbol]
            return rec

        if not pos["tp1_hit"]:
            tp1_hit = (d == 1 and high >= tp1_price) or (d == -1 and low <= tp1_price)
            if tp1_hit:
                tp1_qty = pos["total_qty"] * tp1_frac
                pos["realized_gross"] += d * (tp1_price - entry) * tp1_qty
                pos["realized_fees"] += calc_leg_fees(abs(tp1_price * tp1_qty), mkt_cfg)
                pos["remaining_qty"] -= tp1_qty
                pos["tp1_hit"] = True
                pos["sl"] = entry
                pos["be_activated"] = True
                if alerts is not None:
                    alerts.append(f"[{market}] TP1 HIT ({int(tp1_frac*100)}%) on {symbol} @ {tp1_price:.4g}; runner SL at BE")

        if pos["tp1_hit"]:
            tp2_hit = (d == 1 and high >= tp2_price) or (d == -1 and low <= tp2_price)
            if tp2_hit:
                rem_qty = pos["remaining_qty"]
                gross_tp2 = d * (tp2_price - entry) * rem_qty
                fees_tp2 = calc_leg_fees(abs(tp2_price * rem_qty), mkt_cfg)
                total_gross = pos["realized_gross"] + gross_tp2
                total_fees = pos["realized_fees"] + fees_tp2
                net = total_gross - total_fees
                portfolio["equity"] = round(portfolio["equity"] + net, 2)
                rec = {
                    "market": market,
                    "symbol": symbol,
                    "entry_time": pos["entry_time"],
                    "exit_time": ts_str,
                    "direction": d,
                    "entry_price": round(entry, 5),
                    "stop_loss": round(pos["initial_sl"], 5),
                    "tp1_price": round(tp1_price, 5),
                    "tp2_price": round(tp2_price, 5),
                    "qty": round(pos["total_qty"], 6),
                    "gross_pnl": round(total_gross, 2),
                    "fees": round(total_fees, 2),
                    "net_pnl": round(net, 2),
                    "exit_reason": "TP2_RUNNER",
                    "r_multiple": round(net / pos["risk_dollars"], 3),
                    "equity_after": portfolio["equity"],
                }
                if write_csv:
                    append_trade_csv(rec)
                if alerts is not None:
                    alerts.append(
                        f"[{market}] TP2 RUNNER HIT on {symbol} | Net: INR {net:+.2f} | Equity: INR {portfolio['equity']:,.2f}"
                    )
                del portfolio["open_positions"][symbol]
                return rec
        return None

    if symbol in portfolio["pending_orders"]:
        order = portfolio["pending_orders"][symbol]
        if _is_bar_already_checked(order.get("last_checked_bar"), bar_ts):
            return None
        order["last_checked_bar"] = ts_str
        order["bars_elapsed"] += 1

        d = order["direction"]
        limit_px = order["entry"]
        sl_px = order["sl"]
        invalidated = (d == 1 and low <= sl_px) or (d == -1 and high >= sl_px)
        expired = order["bars_elapsed"] > 10

        if invalidated or expired:
            if alerts is not None:
                reason = "invalidated" if invalidated else "expired after 10 bars"
                alerts.append(f"[{market}] CANCELLED limit on {symbol} ({reason})")
            del portfolio["pending_orders"][symbol]
            return None

        filled = (d == 1 and low <= limit_px) or (d == -1 and high >= limit_px)
        if filled:
            risk_per_unit = abs(limit_px - sl_px)
            if risk_per_unit <= 0:
                del portfolio["pending_orders"][symbol]
                return None
            risk_dollars = portfolio["equity"] * risk_per_trade
            qty = round(risk_dollars / risk_per_unit, 6)
            entry_fee = calc_leg_fees(abs(limit_px * qty), mkt_cfg)
            portfolio["open_positions"][symbol] = {
                "market": market,
                "entry_time": ts_str,
                "last_checked_bar": ts_str,
                "direction": d,
                "entry": limit_px,
                "initial_sl": sl_px,
                "sl": sl_px,
                "tp2": order["tp2"],
                "initial_risk": risk_per_unit,
                "risk_dollars": risk_dollars,
                "total_qty": qty,
                "remaining_qty": qty,
                "realized_gross": 0.0,
                "realized_fees": entry_fee,
                "tp1_hit": False,
                "be_activated": False,
            }
            if alerts is not None:
                alerts.append(
                    f"[{market}] FILLED {'LONG' if d == 1 else 'SHORT'} {symbol} @ {limit_px:.4g} | "
                    f"SL: {sl_px:.4g} | Risk: INR {risk_dollars:.0f}"
                )
            if feat_df is not None and not feat_df.empty and write_csv:
                ai_prob = order.get("ai_win_prob", 0.0)
                chart_df = feat_df.loc[:bar_ts]
                send_trade_chart(
                    df=chart_df if len(chart_df) >= 20 else feat_df,
                    symbol=symbol,
                    side="LONG" if d == 1 else "SHORT",
                    entry=limit_px,
                    sl=sl_px,
                    tp=order["tp2"],
                    balance=portfolio["equity"],
                    strategy_note=f"[{market}] 1H FILLED | ICT Sweep+IFVG (AI {ai_prob:.0%})",
                )
            del portfolio["pending_orders"][symbol]
    return None


def _record_sub_trade(sub_pf: dict, rec: dict) -> None:
    sub_pf["closed_trades"] += 1
    net = float(rec.get("net_pnl", 0.0))
    if net > 0:
        sub_pf["wins"] += 1
        sub_pf["gross_profit"] = round(sub_pf.get("gross_profit", 0.0) + net, 2)
    elif net < 0:
        sub_pf["gross_loss"] = round(sub_pf.get("gross_loss", 0.0) + abs(net), 2)
    rt = sub_pf.setdefault("recent_trades", [])
    rt.insert(
        0,
        {
            "symbol": rec["symbol"],
            "market": rec["market"],
            "exit_time": rec["exit_time"],
            "direction": rec["direction"],
            "r_multiple": rec["r_multiple"],
            "net_pnl": rec["net_pnl"],
            "exit_reason": rec["exit_reason"],
        },
    )
    sub_pf["recent_trades"] = rt[:15]


def _build_chart_entry(
    sym: str,
    market: str,
    ind: pd.DataFrame,
    overlays: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    tail = ind.tail(CHART_BARS_EXPORT)
    bars: List[List[float]] = []
    ema20: List[float] = []
    ema50: List[float] = []
    for ts, row in tail.iterrows():
        bars.append([
            int(ts.timestamp()),
            _smart_round(float(row["open"])),
            _smart_round(float(row["high"])),
            _smart_round(float(row["low"])),
            _smart_round(float(row["close"])),
        ])
        ema20.append(_smart_round(float(row["ema20"])) if np.isfinite(row["ema20"]) else _smart_round(float(row["close"])))
        ema50.append(_smart_round(float(row["ema50"])) if np.isfinite(row["ema50"]) else _smart_round(float(row["close"])))

    last_close = float(tail["close"].iloc[-1])
    prev_close = float(tail["close"].iloc[-25]) if len(tail) >= 25 else float(tail["close"].iloc[0])
    chg_pct = ((last_close - prev_close) / prev_close * 100.0) if prev_close else 0.0

    return {
        "m": market,
        "last": _smart_round(last_close),
        "chg_pct": round(float(chg_pct), 2),
        "bias": int(tail["daily_bias"].iloc[-1]),
        "rsi": round(float(tail["rsi"].iloc[-1]), 1) if np.isfinite(tail["rsi"].iloc[-1]) else 50.0,
        "bars": bars,
        "ema20": ema20,
        "ema50": ema50,
        "overlays": overlays,
    }


def write_scorecard(ledger: dict, ml_stats: Dict[str, Any], strategies_payload: Dict[str, Any]) -> None:
    lines = [
        "# ICT Pulse — Multi-Market & Multi-Strategy Paper-Trading Scorecard",
        "",
        f"**Last Updated (UTC):** `{ledger.get('last_run_utc', 'N/A')}`  ",
        f"**Primary Virtual Balance (ICT + ML):** `INR {ledger['equity']:,.2f}` (Started at `INR {ledger['initial_capital']:,.2f}`)  ",
        f"**Instruments Watched:** `{ledger.get('watched_count', 0)}` across 5 Markets | **Active Strategies:** `7`",
        "",
        "---",
        "",
        "## 1. Strategy Leaderboard (7 Strategies Side-by-Side)",
        "",
        "| Rank | Strategy | 2Y Win Rate | Profit Factor | Expectancy | Live Trades | Live P&L (INR) | Score |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rank, s in enumerate(strategies_payload.get("items", []), start=1):
        bt = s["backtest"]
        lv = s["live"]
        lines.append(
            f"| #{rank} | **{s['name']}** | {bt['win_rate_pct']}% | {bt['profit_factor']} | "
            f"{bt['expectancy_r']:+.2f}R | {lv['closed_trades']} | {lv['net_pnl']:+,.2f} | **{bt['score']}** |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 2. Primary ICT + LightGBM Live Summary",
        "",
        f"- **Open / Pending:** `{len(ledger['open_positions'])} Open / {len(ledger['pending_orders'])} Pending`",
        f"- **Closed Trades:** `{ledger['total_closed_trades']}`",
    ])
    if ml_stats.get("status") == "trained":
        lines.append(
            f"- **2Y OOF Filtered Win Rate:** `{ml_stats.get('oof_filtered_win_rate_pct', 'N/A')}%` "
            f"(`{ml_stats.get('oof_passed_gate', 0)}` approved / `{ml_stats.get('samples', 0)}` setups)"
        )
    lines.append("")
    SCORECARD_PATH.write_text("\n".join(lines), encoding="utf-8")


def _ict_ml_backtest_summary(ml_stats: Dict[str, Any]) -> Dict[str, Any]:
    """Converts existing LightGBM OOF stats into the unified Strategy Leaderboard schema."""
    if ml_stats.get("status") != "trained":
        return summarize_backtest_trades([])

    wr = float(ml_stats.get("oof_filtered_win_rate_pct", 0.0) or 0.0)
    total = int(ml_stats.get("oof_passed_gate", 0) or ml_stats.get("samples", 0) or 0)
    p = wr / 100.0
    # Conservative R-profile approximation matching 0.95R TP1 (80%) / 2.2R TP2 (20%) vs -1R SL
    exp_r = round(p * 1.1 - (1.0 - p) * 0.95, 3)
    pf = round((p * 1.1) / max((1.0 - p) * 0.95, 0.05), 2) if p < 1 else 9.99
    sample_factor = min(1.0, total / 120.0)
    score = round(max(0.0, (wr * 0.45 + min(pf, 3.0) * 18.0 + max(exp_r, -0.5) * 28.0) * (0.6 + 0.4 * sample_factor)), 1)

    by_market = {}
    for mkt, info in (ml_stats.get("oof_by_market") or {}).items():
        m_wr = float(info.get("ai_wr_pct") if info.get("ai_wr_pct") is not None else info.get("baseline_wr_pct", 0.0))
        mp = m_wr / 100.0
        by_market[mkt] = {
            "trades": int(info.get("ai_approved") or info.get("oof_setups") or 0),
            "win_rate_pct": round(m_wr, 1),
            "profit_factor": round((mp * 1.1) / max((1.0 - mp) * 0.95, 0.05), 2),
            "expectancy_r": round(mp * 1.1 - (1.0 - mp) * 0.95, 3),
        }

    return {
        "total_trades": total,
        "win_rate_pct": round(wr, 1),
        "profit_factor": pf,
        "expectancy_r": exp_r,
        "net_return_pct": round(total * exp_r * 0.45, 2),
        "max_drawdown_pct": round(max(2.5, (1.0 - p) * 14.0), 2),
        "score": score,
        "by_market": by_market,
        "monthly_cohorts": [],
    }


def run_cycle() -> None:
    ledger = load_ledger()
    gatekeeper = PooledWalkForwardGatekeeper(prob_threshold=0.54)

    symbol_features: Dict[str, pd.DataFrame] = {}
    symbol_indicators: Dict[str, pd.DataFrame] = {}
    symbol_markets: Dict[str, str] = {}
    total_candles_scanned = 0
    htf_aligned_bars = 0

    for market, mkt_cfg in MARKET_CONFIGS.items():
        logger.info(f"=== Scanning {market} ({len(mkt_cfg['symbols'])} instruments) ===")
        bench_1h, _, _ = fetch_1h_4h_and_daily(mkt_cfg["benchmark"], market, mkt_cfg)
        engine = CausalICTEngine(
            StrategyConfig(
                killzone_tz=mkt_cfg["tz"],
                killzone_start=mkt_cfg["killzone_start"],
                killzone_end=mkt_cfg["killzone_end"],
                risk_per_trade=ledger["risk_per_trade"],
            )
        )

        for sym in mkt_cfg["symbols"]:
            df_1h, df_4h, df_1d = fetch_1h_4h_and_daily(sym, market, mkt_cfg)
            if len(df_1h) < 260 or len(df_1d) < 205:
                logger.warning(f"Skipping {sym}: insufficient history ({len(df_1h)} 1H / {len(df_1d)} 1D).")
                continue

            corr_arg = None if sym == mkt_cfg["benchmark"] else bench_1h
            feat_df = engine.generate_signals_and_features(df_1h, df_1d, corr_df=corr_arg, mtf_df=df_4h)
            ind_df = compute_shared_indicators(df_1h, df_1d)

            symbol_features[sym] = feat_df
            symbol_indicators[sym] = ind_df
            symbol_markets[sym] = market
            total_candles_scanned += len(df_1h)
            htf_aligned_bars += int((ind_df["daily_bias"] != 0).sum())

    if not symbol_features:
        logger.error("No market data could be downloaded. Exiting cleanly.")
        return

    ledger["watched_count"] = len(symbol_features)

    # 1. Fit & evaluate primary ICT + LightGBM strategy
    ml_stats = gatekeeper.fit_on_basket(symbol_features, symbol_markets)
    ledger["last_ml_summary"] = ml_stats
    logger.info(f"ICT + LightGBM Summary: {ml_stats}")

    alerts: List[str] = []
    cursors = ledger.setdefault("symbol_last_processed_bar", {})
    sub_portfolios = ledger.setdefault("strategy_portfolios", {})
    for sid in STRATEGY_CATALOG:
        sub_portfolios.setdefault(sid, _default_sub_portfolio())

    raw_signals_count = int(ml_stats.get("samples", 0) or 0)
    approved_count = int(ml_stats.get("oof_passed_gate", 0) or 0)

    # 2. Primary ICT loop (maintains exact compatibility with paper_ledger.json + trades.csv)
    ict_sub = sub_portfolios["ICT_SMC_ML"]
    for sym, feat_df in symbol_features.items():
        market = symbol_markets[sym]
        mkt_cfg = MARKET_CONFIGS[market]
        unseen_bars = get_unseen_bars(sym, feat_df, ledger)
        if unseen_bars.empty:
            continue

        signal_cutoff_ts = feat_df.index[-min(MAX_SIGNAL_CATCHUP_BARS, len(feat_df))]
        for bar_ts, bar in unseen_bars.iterrows():
            closed_rec = update_positions_and_orders(
                sym, market, mkt_cfg, bar, bar_ts, ledger,
                ledger["risk_per_trade"], alerts=alerts, feat_df=feat_df, write_csv=True,
                be_r=0.55, tp1_r=0.95, tp1_frac=0.80,
            )
            if closed_rec:
                ledger["total_closed_trades"] += 1
                _record_sub_trade(ict_sub, closed_rec)

            if (
                bar_ts >= signal_cutoff_ts
                and int(bar["signal"]) != 0
                and sym not in ledger["open_positions"]
                and sym not in ledger["pending_orders"]
            ):
                win_prob = gatekeeper.predict_probability(bar)
                direction = int(bar["signal"])
                entry_val = round(float(bar["limit_entry"]), 5)
                sl_val = round(float(bar["stop_loss"]), 5)
                tp2_val = round(float(bar["tp2_target"]), 5)
                active_count = len(ledger["open_positions"]) + len(ledger["pending_orders"])

                if win_prob >= gatekeeper.prob_threshold:
                    if active_count < ledger["max_open_positions"]:
                        record_raw_signal(
                            ledger, "ICT_SMC_ML", sym, market, bar_ts, direction,
                            win_prob, gatekeeper.prob_threshold, "APPROVED", entry_val, sl_val, tp2_val,
                        )
                        ledger["pending_orders"][sym] = {
                            "market": market,
                            "created_bar_time": bar_ts.isoformat(),
                            "last_checked_bar": bar_ts.isoformat(),
                            "bars_elapsed": 0,
                            "direction": direction,
                            "entry": entry_val,
                            "sl": sl_val,
                            "tp2": tp2_val,
                            "ai_win_prob": round(win_prob, 3),
                        }
                        alerts.append(
                            f"[{market}] NEW 1H LIMIT: {'BUY' if direction == 1 else 'SELL'} {sym} @ "
                            f"{entry_val:.4g} | SL: {sl_val:.4g} | AI Win Prob: {win_prob:.1%}"
                        )
                        chart_df = feat_df.loc[:bar_ts]
                        send_trade_chart(
                            df=chart_df if len(chart_df) >= 20 else feat_df,
                            symbol=sym,
                            side="BUY" if direction == 1 else "SELL",
                            entry=entry_val,
                            sl=sl_val,
                            tp=tp2_val,
                            balance=ledger["equity"],
                            strategy_note=f"[{market}] 1H LIMIT | ICT Sweep+IFVG (AI {win_prob:.0%})",
                        )
                    else:
                        record_raw_signal(
                            ledger, "ICT_SMC_ML", sym, market, bar_ts, direction,
                            win_prob, gatekeeper.prob_threshold, "SLOT_FULL", entry_val, sl_val, tp2_val,
                        )
                else:
                    record_raw_signal(
                        ledger, "ICT_SMC_ML", sym, market, bar_ts, direction,
                        win_prob, gatekeeper.prob_threshold, "REJECTED", entry_val, sl_val, tp2_val,
                    )

        # Mirror ICT primary live positions/equity into its leaderboard sub-portfolio
        ict_sub["equity"] = ledger["equity"]
        ict_sub["open_positions"] = ledger["open_positions"]
        ict_sub["pending_orders"] = ledger["pending_orders"]
        ict_sub["closed_trades"] = ledger["total_closed_trades"]

    # 3. Multi-Strategy Suite (6 additional strategies — live paper + 2-year backtest)
    bt_trades_by_strat: Dict[str, List[Dict[str, Any]]] = {sid: [] for sid in EXTRA_STRATEGY_IDS}
    charts_overlays: Dict[str, Dict[str, Dict[str, Any]]] = {sym: {} for sym in symbol_indicators}

    # Include ICT active overlays
    for sym, pos in ledger["open_positions"].items():
        if sym in charts_overlays:
            charts_overlays[sym]["ICT_SMC_ML"] = {
                "d": pos["direction"], "e": _smart_round(pos["entry"]),
                "sl": _smart_round(pos["sl"]), "tp": _smart_round(pos["tp2"]), "st": "OPEN",
            }
    for sym, ord_ in ledger["pending_orders"].items():
        if sym in charts_overlays:
            charts_overlays[sym]["ICT_SMC_ML"] = {
                "d": ord_["direction"], "e": _smart_round(ord_["entry"]),
                "sl": _smart_round(ord_["sl"]), "tp": _smart_round(ord_["tp2"]), "st": "LIMIT",
            }

    for sid in EXTRA_STRATEGY_IDS:
        meta = STRATEGY_CATALOG[sid]
        pf = sub_portfolios[sid]
        for sym, ind_df in symbol_indicators.items():
            market = symbol_markets[sym]
            mkt_cfg = MARKET_CONFIGS[market]
            sig_df = generate_strategy_signals(sid, ind_df)

            # Historical zero-lookahead 2Y simulation
            sym_bt = backtest_strategy_on_symbol(
                sig_df, meta, market,
                slippage_bps=mkt_cfg["slippage_bps"],
                fee_bps=mkt_cfg["fee_bps"],
            )
            bt_trades_by_strat[sid].extend(sym_bt)

            # Live unseen bar replay for this strategy's independent ₹1,00,000 portfolio
            unseen = get_unseen_bars(sym, sig_df, ledger)
            if unseen.empty:
                continue
            cutoff_ts = sig_df.index[-min(MAX_SIGNAL_CATCHUP_BARS, len(sig_df))]
            for bar_ts, bar in unseen.iterrows():
                closed = update_positions_and_orders(
                    sym, market, mkt_cfg, bar, bar_ts, pf,
                    risk_per_trade=ledger["risk_per_trade"],
                    alerts=None, feat_df=None, write_csv=False,
                    be_r=meta.be_r, tp1_r=meta.rr_tp1, tp1_frac=0.75,
                )
                if closed:
                    _record_sub_trade(pf, closed)

                if (
                    bar_ts >= cutoff_ts
                    and int(bar["signal"]) != 0
                    and sym not in pf["open_positions"]
                    and sym not in pf["pending_orders"]
                ):
                    direction = int(bar["signal"])
                    entry_val = float(bar["limit_entry"])
                    sl_val = float(bar["stop_loss"])
                    tp2_val = float(bar["tp2_target"])
                    conf = float(bar["confidence"])
                    active_c = len(pf["open_positions"]) + len(pf["pending_orders"])
                    if active_c < ledger["max_open_positions"]:
                        record_raw_signal(
                            ledger, sid, sym, market, bar_ts, direction,
                            conf, 0.50, "APPROVED", entry_val, sl_val, tp2_val,
                        )
                        pf["pending_orders"][sym] = {
                            "market": market,
                            "created_bar_time": bar_ts.isoformat(),
                            "last_checked_bar": bar_ts.isoformat(),
                            "bars_elapsed": 0,
                            "direction": direction,
                            "entry": round(entry_val, 5),
                            "sl": round(sl_val, 5),
                            "tp2": round(tp2_val, 5),
                            "ai_win_prob": round(conf, 3),
                        }
                    else:
                        record_raw_signal(
                            ledger, sid, sym, market, bar_ts, direction,
                            conf, 0.50, "SLOT_FULL", entry_val, sl_val, tp2_val,
                        )

            # Save latest active overlay for Multi-Chart Wall
            if sym in pf["open_positions"]:
                p = pf["open_positions"][sym]
                charts_overlays[sym][sid] = {
                    "d": p["direction"], "e": _smart_round(p["entry"]),
                    "sl": _smart_round(p["sl"]), "tp": _smart_round(p["tp2"]), "st": "OPEN",
                }
            elif sym in pf["pending_orders"]:
                o = pf["pending_orders"][sym]
                charts_overlays[sym][sid] = {
                    "d": o["direction"], "e": _smart_round(o["entry"]),
                    "sl": _smart_round(o["sl"]), "tp": _smart_round(o["tp2"]), "st": "LIMIT",
                }

    # Advance per-symbol bar cursors AFTER all 7 strategies have replayed unseen bars
    for sym, ind_df in symbol_indicators.items():
        cursors[sym] = ind_df.index[-1].isoformat()

    # 4. Build Strategy Leaderboard Payload
    strat_items: List[Dict[str, Any]] = []
    all_bt_trades = 0
    all_bt_wins = 0
    for sid, meta in STRATEGY_CATALOG.items():
        if sid == "ICT_SMC_ML":
            bt_summary = _ict_ml_backtest_summary(ml_stats)
        else:
            bt_list = bt_trades_by_strat[sid]
            bt_summary = summarize_backtest_trades(bt_list, risk_pct=ledger["risk_per_trade"])
            all_bt_trades += bt_summary["total_trades"]
            all_bt_wins += sum(1 for t in bt_list if t["win"])

        pf = sub_portfolios[sid]
        gp = float(pf.get("gross_profit", 0.0))
        gl = float(pf.get("gross_loss", 0.0))
        live_closed = int(pf.get("closed_trades", 0))
        live_wins = int(pf.get("wins", 0))
        if sid == "ICT_SMC_ML":
            live_net = round(ledger["equity"] - ledger["initial_capital"], 2)
        else:
            live_net = round(pf["equity"] - pf["initial_capital"], 2)

        strat_items.append({
            "id": sid,
            "name": meta.name,
            "short_name": meta.short_name,
            "category": meta.category,
            "description": meta.description,
            "color": meta.color,
            "backtest": bt_summary,
            "live": {
                "equity": pf["equity"],
                "net_pnl": live_net,
                "return_pct": round((live_net / INITIAL_CAPITAL) * 100.0, 2),
                "closed_trades": live_closed,
                "win_rate_pct": round((live_wins / live_closed) * 100.0, 1) if live_closed else 0.0,
                "profit_factor": round(gp / gl, 2) if gl > 0 else (9.99 if gp > 0 else 0.0),
                "open_count": len(pf["open_positions"]),
                "pending_count": len(pf["pending_orders"]),
                "open_positions": pf["open_positions"],
                "pending_orders": pf["pending_orders"],
                "recent_trades": pf.get("recent_trades", [])[:10],
            },
        })

    strat_items.sort(key=lambda x: x["backtest"]["score"], reverse=True)
    strategies_payload = {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "recommended_id": strat_items[0]["id"] if strat_items else "ICT_SMC_ML",
        "items": strat_items,
    }

    # 5. Build Compact Multi-Chart Snapshot Payload (all 32 symbols)
    charts_payload = {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "interval": "1h",
        "symbols": {
            sym: _build_chart_entry(sym, symbol_markets[sym], ind_df, charts_overlays.get(sym, {}))
            for sym, ind_df in symbol_indicators.items()
        },
    }

    # 6. Signal Conversion Funnel (for Orbit Funnel visual)
    live_fills = sum(len(sub_portfolios[sid]["open_positions"]) + sub_portfolios[sid]["closed_trades"] for sid in STRATEGY_CATALOG)
    live_wins_total = sum(sub_portfolios[sid]["wins"] for sid in STRATEGY_CATALOG)
    ledger["signal_funnel"] = {
        "candles_scanned": total_candles_scanned,
        "htf_aligned": htf_aligned_bars,
        "raw_setups": raw_signals_count + all_bt_trades,
        "approved": approved_count + all_bt_trades,
        "filled": approved_count + live_fills,
        "wins": int(round(approved_count * (float(ml_stats.get("oof_filtered_win_rate_pct", 0) or 0) / 100.0))) + all_bt_wins + live_wins_total,
    }

    # 7. Persist local files + push all 3 Firestore docs
    save_ledger(ledger)
    CHARTS_JSON_PATH.write_text(json.dumps(charts_payload, separators=(",", ":")), encoding="utf-8")
    STRATEGIES_JSON_PATH.write_text(json.dumps(strategies_payload, separators=(",", ":")), encoding="utf-8")
    write_scorecard(ledger, ml_stats, strategies_payload)
    sync_to_firestore(
        ledger,
        TRADES_CSV_PATH,
        charts_payload=charts_payload,
        strategies_payload=strategies_payload,
    )

    logger.info(
        f"Multi-strategy cycle complete | Instruments: {len(symbol_indicators)} | "
        f"Top Ranked: {strategies_payload['recommended_id']} | "
        f"Primary Equity: INR {ledger['equity']:,.2f}"
    )

    if alerts:
        net_pnl = ledger["equity"] - ledger["initial_capital"]
        pnl_pct = (net_pnl / ledger["initial_capital"]) * 100.0 if ledger["initial_capital"] else 0.0
        summary = (
            "*ICT Pulse Multi-Strategy Bot (1H)*\n"
            + "\n".join(f"- {a}" for a in alerts)
            + f"\n\n*Primary Balance:* `INR {ledger['equity']:,.2f}` | *P&L:* `INR {net_pnl:+,.2f} ({pnl_pct:+.2f}%)`"
        )
        send_telegram_alert(summary)


if __name__ == "__main__":
    run_cycle()
