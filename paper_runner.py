"""Global multi-market, 16-strategy 1H/4H/10Y-Daily cloud paper-trading runner.

Runs all 16 strategies simultaneously (primary ICT Sweep + IFVG + LightGBM engine plus
15 quantitative strategies from strategy_suite.py) across 32 liquid instruments spanning
India NSE, US Equities/ETFs, Crypto (24/7), Forex (24/5), and Metals/Energy.

Key features:
  - Every strategy trades live on its own independent INR 1,00,000 paper sub-portfolio
  - Apples-to-apples, fee-adjusted intrabar simulation for ALL 16 strategies (incl. ICT + ML)
  - 12-month monthly cohorts populated across every strategy (incl. ICT + ML)
  - Expanded 10-year Daily + 2-year 1H multi-horizon ML training (strictly zero lookahead)
  - Clean comma-formatted Telegram alerts (no scientific notation like 4.564e+04)
  - Compact Cloud Firestore sync across bot_state/live, bot_state/charts, bot_state/strategies
"""
import csv
import html
import json
import logging
import os
import re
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
    ML_FEATURE_COLS,
    STRATEGY_CATALOG,
    backtest_strategy_on_symbol,
    compute_capped_position_size,
    compute_shared_indicators,
    compute_ensemble_weights,
    effective_max_fee_r,
    evaluate_walk_forward_ml_filter,
    fit_strategy_ml_gate,
    generate_strategy_signals,
    predict_ml_prob,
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

MAX_MANAGE_CATCHUP_BARS = 24
MAX_SIGNAL_CATCHUP_BARS = 3
MAX_RECENT_SIGNALS = 60
CHART_BARS_EXPORT = 52
INITIAL_CAPITAL = 100000.0
DEFAULT_RISK_PCT = 0.0075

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


def fmt_price(val: float) -> str:
    """Human-readable price formatting — eliminates scientific notation such as 4.564e+04."""
    try:
        v = float(val)
    except (TypeError, ValueError):
        return "0.00"
    if not np.isfinite(v):
        return "0.00"
    av = abs(v)
    if av >= 10.0:
        return f"{v:,.2f}"
    if av >= 1.0:
        return f"{v:.4f}"
    return f"{v:.5f}"


MARKET_LABELS: Dict[str, str] = {
    "INDIA": "India",
    "US": "US",
    "CRYPTO": "Crypto",
    "FOREX": "Forex",
    "METALS": "Metals",
}


def _mkt_label(market: str) -> str:
    return MARKET_LABELS.get(market, market)


def _fmt_inr_signed(val: float) -> str:
    sign = "+" if val >= 0 else "-"
    return f"{sign}₹{abs(val):,.2f}"


def send_telegram_alert(message: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return
    try:
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        resp = requests.post(
            url,
            json={"chat_id": chat_id, "text": message, "parse_mode": "HTML"},
            timeout=10,
        )
        if resp.status_code != 200:
            plain = re.sub(r"<[^>]+>", "", message)
            requests.post(url, json={"chat_id": chat_id, "text": plain}, timeout=10)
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
            logger.warning(f"Download attempt {attempt + 1} failed for {symbol} ({interval}, {period}): {exc}")
        time.sleep(0.8 * (attempt + 1))
    return pd.DataFrame()


def fetch_1h_4h_and_daily(
    symbol: str, market: str, cfg: Dict[str, Any]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Downloads max 1H lookback (729d) plus 10Y Daily macro regime history."""
    time.sleep(0.12)
    df_1h = _yf_download_with_retry(symbol, "729d", "1h")
    df_1d = _yf_download_with_retry(symbol, "10y", "1d")
    if df_1d.empty:
        df_1d = _yf_download_with_retry(symbol, "5y", "1d")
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


MAX_PER_MARKET_POSITIONS = 2


def _count_market_exposure(pf: dict, target_market: str) -> int:
    cnt = 0
    for p in (pf.get("open_positions") or {}).values():
        if p.get("market") == target_market:
            cnt += 1
    for o in (pf.get("pending_orders") or {}).values():
        if o.get("market") == target_market:
            cnt += 1
    return cnt


def _portfolio_used_notional(pf: dict) -> float:
    used = 0.0
    for p in (pf.get("open_positions") or {}).values():
        used += abs(float(p.get("entry", 0.0)) * float(p.get("remaining_qty", 0.0)))
    return used


def _estimate_roundtrip_fee_r(
    entry_px: float,
    sl_px: float,
    equity: float,
    risk_pct: float,
    mkt_cfg: Dict[str, Any],
    market: str = "US",
    used_notional: float = 0.0,
) -> float:
    risk_unit = abs(entry_px - sl_px)
    qty, actual_risk_dollars, _, _ = compute_capped_position_size(
        entry_px, risk_unit, equity, risk_pct, market, used_notional=used_notional
    )
    if qty <= 0 or actual_risk_dollars <= 0:
        return 999.0
    rt_fee = calc_leg_fees(abs(entry_px * qty), mkt_cfg) * 2.0
    return rt_fee / max(actual_risk_dollars, 1.0)


def _open_position_now(
    symbol: str,
    market: str,
    mkt_cfg: Dict[str, Any],
    direction: int,
    entry_px: float,
    sl_px: float,
    tp2_px: float,
    bar_ts: pd.Timestamp,
    portfolio: dict,
    risk_per_trade: float,
    alerts: Optional[List[str]] = None,
) -> bool:
    risk_per_unit = abs(entry_px - sl_px)
    if risk_per_unit <= 0:
        return False
    used_notional = _portfolio_used_notional(portfolio)
    qty, actual_risk_dollars, notional, _ = compute_capped_position_size(
        entry_px, risk_per_unit, portfolio["equity"], risk_per_trade, market, used_notional=used_notional
    )
    if qty <= 0 or actual_risk_dollars <= 0:
        return False
    ts_str = bar_ts.isoformat()
    qty = round(qty, 6)
    entry_fee = calc_leg_fees(abs(entry_px * qty), mkt_cfg)
    portfolio["open_positions"][symbol] = {
        "market": market,
        "entry_time": ts_str,
        "last_checked_bar": ts_str,
        "bars_held": 0,
        "direction": direction,
        "entry": round(entry_px, 5),
        "initial_sl": round(sl_px, 5),
        "sl": round(sl_px, 5),
        "tp2": round(tp2_px, 5),
        "initial_risk": risk_per_unit,
        "risk_dollars": round(actual_risk_dollars, 2),
        "target_risk_dollars": round(portfolio["equity"] * risk_per_trade, 2),
        "notional_inr": round(notional, 2),
        "total_qty": qty,
        "remaining_qty": qty,
        "realized_gross": 0.0,
        "realized_fees": entry_fee,
        "tp1_hit": False,
        "be_activated": False,
    }
    if alerts is not None:
        side_lbl = "Buy" if direction == 1 else "Sell"
        alerts.append(
            f"<b>Trade Entered — {html.escape(symbol)}</b> ({_mkt_label(market)})\n"
            f"Direction: {side_lbl} at {fmt_price(entry_px)}\n"
            f"Stop Loss: {fmt_price(sl_px)} | Final Target: {fmt_price(tp2_px)}\n"
            f"Capital Used: ₹{notional:,.0f} | Max Risk: ₹{actual_risk_dollars:,.0f}"
        )
    return True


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
        "risk_per_trade": DEFAULT_RISK_PCT,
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
        "history_daily_bars": 0,
        "history_1h_bars": 0,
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
    tp1_r: float = 0.95,
    tp1_frac: float = 0.75,
    max_hold_bars: int = 42,
) -> Optional[dict]:
    """Generic causal bar processor shared by all 16 strategies."""
    open_px = float(bar["open"]) if "open" in bar else float(bar["close"])
    high = float(bar["high"])
    low = float(bar["low"])
    close = float(bar["close"])
    ts_str = bar_ts.isoformat()

    if symbol not in portfolio["open_positions"] and symbol in portfolio["pending_orders"]:
        order = portfolio["pending_orders"][symbol]
        if order.get("order_type") == "MARKET_NEXT_OPEN":
            if _is_bar_already_checked(order.get("last_checked_bar"), bar_ts):
                return None
            d = order["direction"]
            sl_px = float(order["sl"])
            tp2_px = float(order["tp2"])
            del portfolio["pending_orders"][symbol]
            if not np.isfinite(open_px) or open_px <= 0:
                return None
            if (d == 1 and (open_px <= sl_px or tp2_px <= open_px)) or (d == -1 and (open_px >= sl_px or tp2_px >= open_px)):
                if alerts is not None:
                    alerts.append(
                        f"<b>Order Cancelled — {html.escape(symbol)}</b> ({_mkt_label(market)})\n"
                        f"Reason: Opened past stop loss or target at {fmt_price(open_px)}"
                    )
                return None
            opened = _open_position_now(
                symbol, market, mkt_cfg, d, open_px, sl_px, tp2_px,
                bar_ts, portfolio, risk_per_trade, alerts=alerts,
            )
            if not opened:
                return None
            portfolio["open_positions"][symbol]["last_checked_bar"] = None

    if symbol in portfolio["open_positions"]:
        pos = portfolio["open_positions"][symbol]
        if _is_bar_already_checked(pos.get("last_checked_bar"), bar_ts):
            return None
        pos["last_checked_bar"] = ts_str
        pos["bars_held"] = int(pos.get("bars_held", 0)) + 1

        d = pos["direction"]
        entry = pos["entry"]
        risk = pos["initial_risk"]
        tp1_price = entry + (d * tp1_r * risk)
        tp2_price = pos["tp2"]
        r_denom = float(pos.get("target_risk_dollars") or pos["risk_dollars"] or 1.0)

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
            if pos["tp1_hit"]:
                reason = "TP1_BE_EXIT"
            elif pos["be_activated"]:
                reason = "BE_STOP"
            else:
                reason = "STOP_LOSS"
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
                "r_multiple": round(net / r_denom, 3),
                "equity_after": portfolio["equity"],
            }
            if write_csv:
                append_trade_csv(rec)
            if alerts is not None:
                reason_title = {
                    "STOP_LOSS": "Stop Loss Hit",
                    "TP1_BE_EXIT": "Closed at Breakeven (after Target 1)",
                    "BE_STOP": "Closed at Breakeven",
                }.get(reason, "Trade Closed")
                pnl_lbl = "Profit" if net >= 0 else "Loss"
                alerts.append(
                    f"<b>{reason_title} — {html.escape(symbol)}</b> ({_mkt_label(market)})\n"
                    f"Closed at {fmt_price(sl)}\n"
                    f"{pnl_lbl}: {_fmt_inr_signed(net)} ({rec['r_multiple']:+.2f}R)"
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
                    rem_pct = 100 - int(tp1_frac * 100)
                    alerts.append(
                        f"<b>First Target Hit — {html.escape(symbol)}</b> ({_mkt_label(market)})\n"
                        f"Booked {int(tp1_frac * 100)}% profit at {fmt_price(tp1_price)}\n"
                        f"Stop Loss moved to entry (breakeven) for remaining {rem_pct}%"
                    )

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
                    "r_multiple": round(net / r_denom, 3),
                    "equity_after": portfolio["equity"],
                }
                if write_csv:
                    append_trade_csv(rec)
                if alerts is not None:
                    pnl_lbl = "Profit" if net >= 0 else "Loss"
                    alerts.append(
                        f"<b>Final Target Hit — {html.escape(symbol)}</b> ({_mkt_label(market)})\n"
                        f"Closed at {fmt_price(tp2_price)}\n"
                        f"{pnl_lbl}: {_fmt_inr_signed(net)} ({rec['r_multiple']:+.2f}R)"
                    )
                del portfolio["open_positions"][symbol]
                return rec

        if pos["bars_held"] >= max_hold_bars:
            rem_qty = pos["remaining_qty"]
            gross_time = d * (close - entry) * rem_qty
            fees_time = calc_leg_fees(abs(close * rem_qty), mkt_cfg)
            total_gross = pos["realized_gross"] + gross_time
            total_fees = pos["realized_fees"] + fees_time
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
                "exit_reason": "TIME_EXIT",
                "r_multiple": round(net / r_denom, 3),
                "equity_after": portfolio["equity"],
            }
            if write_csv:
                append_trade_csv(rec)
            if alerts is not None:
                pnl_lbl = "Profit" if net >= 0 else "Loss"
                alerts.append(
                    f"<b>Trade Closed ({max_hold_bars}h Time Limit) — {html.escape(symbol)}</b> ({_mkt_label(market)})\n"
                    f"Closed at {fmt_price(close)}\n"
                    f"{pnl_lbl}: {_fmt_inr_signed(net)} ({rec['r_multiple']:+.2f}R)"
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
                reason_txt = "Price hit stop loss before entry" if invalidated else "Expired after 10 hours without filling"
                alerts.append(
                    f"<b>Order Cancelled — {html.escape(symbol)}</b> ({_mkt_label(market)})\n"
                    f"Reason: {reason_txt}"
                )
            del portfolio["pending_orders"][symbol]
            return None

        filled = (d == 1 and low < limit_px) or (d == -1 and high > limit_px)
        if filled:
            risk_per_unit = abs(limit_px - sl_px)
            if risk_per_unit <= 0:
                del portfolio["pending_orders"][symbol]
                return None
            used_notional = _portfolio_used_notional(portfolio)
            qty, actual_risk_dollars, notional, _ = compute_capped_position_size(
                limit_px, risk_per_unit, portfolio["equity"], risk_per_trade, market, used_notional=used_notional
            )
            if qty <= 0 or actual_risk_dollars <= 0:
                if alerts is not None:
                    alerts.append(
                        f"<b>Order Skipped — {html.escape(symbol)}</b> ({_mkt_label(market)})\n"
                        f"Reason: Account capital limit reached"
                    )
                del portfolio["pending_orders"][symbol]
                return None
            qty = round(qty, 6)
            entry_fee = calc_leg_fees(abs(limit_px * qty), mkt_cfg)
            portfolio["open_positions"][symbol] = {
                "market": market,
                "entry_time": ts_str,
                "last_checked_bar": ts_str,
                "bars_held": 0,
                "direction": d,
                "entry": limit_px,
                "initial_sl": sl_px,
                "sl": sl_px,
                "tp2": order["tp2"],
                "initial_risk": risk_per_unit,
                "risk_dollars": round(actual_risk_dollars, 2),
                "target_risk_dollars": round(portfolio["equity"] * risk_per_trade, 2),
                "notional_inr": round(notional, 2),
                "total_qty": qty,
                "remaining_qty": qty,
                "realized_gross": 0.0,
                "realized_fees": entry_fee,
                "tp1_hit": False,
                "be_activated": False,
            }
            if alerts is not None:
                side_lbl = "Buy" if d == 1 else "Sell"
                alerts.append(
                    f"<b>Trade Entered — {html.escape(symbol)}</b> ({_mkt_label(market)})\n"
                    f"Direction: {side_lbl} at {fmt_price(limit_px)}\n"
                    f"Stop Loss: {fmt_price(sl_px)} | Final Target: {fmt_price(order['tp2'])}\n"
                    f"Capital Used: ₹{notional:,.0f} | Max Risk: ₹{actual_risk_dollars:,.0f}"
                )
            if feat_df is not None and not feat_df.empty and write_csv:
                ai_prob = order.get("ai_win_prob", 0.0)
                gate_note = f"AI {ai_prob:.0%}" if order.get("gate_active", True) else "Rules Only (AI Off)"
                chart_df = feat_df.loc[:bar_ts]
                send_trade_chart(
                    df=chart_df if len(chart_df) >= 20 else feat_df,
                    symbol=symbol,
                    side="LONG" if d == 1 else "SHORT",
                    entry=limit_px,
                    sl=sl_px,
                    tp=order["tp2"],
                    balance=portfolio["equity"],
                    strategy_note=f"{_mkt_label(market)} | Trade Entered | {gate_note}",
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

    trimmed_ov: Dict[str, Dict[str, Any]] = {}
    if "ICT_SMC_ML" in overlays:
        trimmed_ov["ICT_SMC_ML"] = overlays["ICT_SMC_ML"]
    for k, v in overlays.items():
        if k != "ICT_SMC_ML" and len(trimmed_ov) < 5:
            trimmed_ov[k] = v

    return {
        "m": market,
        "last": _smart_round(last_close),
        "chg_pct": round(float(chg_pct), 2),
        "bias": int(tail["daily_bias"].iloc[-1]),
        "rsi": round(float(tail["rsi"].iloc[-1]), 1) if np.isfinite(tail["rsi"].iloc[-1]) else 50.0,
        "adx": round(float(tail["adx"].iloc[-1]), 1) if np.isfinite(tail["adx"].iloc[-1]) else 20.0,
        "bars": bars,
        "ema20": ema20,
        "ema50": ema50,
        "overlays": trimmed_ov,
    }


def _enrich_ict_features_for_bt(feat_df: pd.DataFrame, ind_df: pd.DataFrame) -> pd.DataFrame:
    merged = feat_df.copy()
    for col in ML_FEATURE_COLS:
        if col in ind_df.columns and col not in merged.columns:
            merged[col] = ind_df[col].reindex(merged.index)
    return merged


def write_scorecard(ledger: dict, ml_stats: Dict[str, Any], strategies_payload: Dict[str, Any]) -> None:
    lines = [
        "# ICT Pulse — 16-Strategy Multi-Market Scorecard (Fee-Adjusted)",
        "",
        f"**Last Updated (UTC):** `{ledger.get('last_run_utc', 'N/A')}`  ",
        f"**Primary Virtual Balance (ICT + ML):** `INR {ledger['equity']:,.2f}` (Started at `INR {ledger['initial_capital']:,.2f}`)  ",
        f"**Instruments:** `{ledger.get('watched_count', 0)}` (5 Markets) | **1H Bars:** `{ledger.get('history_1h_bars', 0):,}` | **10Y Daily Bars:** `{ledger.get('history_daily_bars', 0):,}`",
        "",
        "---",
        "",
        "## 1. Apples-to-Apples Strategy Leaderboard (2Y 1H Fee-Adjusted)",
        "",
        "| Rank | Strategy | 2Y Trades | Win % | Non-Loss % | PF | Exp (R) | 10Y 1D PF | ML OOF WR | Live P&L | Score |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rank, s in enumerate(strategies_payload.get("items", []), start=1):
        bt = s["backtest"]
        m10 = s.get("macro_10y") or {}
        mlf = s.get("ml_filtered") or {}
        lv = s["live"]
        pf10 = f"{m10['profit_factor']:.2f}" if m10.get("total_trades") else "—"
        ml_wr = f"{mlf['win_rate_pct']:.1f}%" if mlf else "—"
        lines.append(
            f"| #{rank} | **{s['short_name']}** | {bt['total_trades']} | {bt['win_rate_pct']}% | "
            f"{bt.get('non_loss_rate_pct', bt['win_rate_pct'])}% | {bt['profit_factor']} | "
            f"{bt['expectancy_r']:+.2f}R | {pf10} | {ml_wr} | {lv['net_pnl']:+,.2f} | **{bt['score']}** |"
        )
    lines.append("")
    if ml_stats:
        g_st = ml_stats.get("gate_status", "ACTIVE" if ml_stats.get("status") == "trained" else "GATE_OFF")
        lines.extend([
            "## 2. Primary ICT LightGBM Gatekeeper Report",
            "",
            f"- **Gate Status:** `{g_st}` | **Threshold:** `{ml_stats.get('active_threshold', 0.0)}` | **Historical Setups:** `{ml_stats.get('samples', 0)}` | **OOF Approved:** `{ml_stats.get('oof_passed_gate', 0)}` | **OOF Win Rate:** `{ml_stats.get('oof_filtered_win_rate_pct', 'N/A')}%`",
            "",
        ])
    SCORECARD_PATH.write_text("\n".join(lines), encoding="utf-8")


def run_cycle() -> None:
    ledger = load_ledger()
    gatekeeper = PooledWalkForwardGatekeeper(prob_threshold=0.54)
    risk_pct = float(ledger.get("risk_per_trade", DEFAULT_RISK_PCT))
    risk_inr = INITIAL_CAPITAL * risk_pct

    symbol_features: Dict[str, pd.DataFrame] = {}
    symbol_indicators_1h: Dict[str, pd.DataFrame] = {}
    symbol_indicators_1d: Dict[str, pd.DataFrame] = {}
    symbol_markets: Dict[str, str] = {}
    total_1h_bars = 0
    total_1d_bars = 0
    htf_aligned_bars = 0

    for market, mkt_cfg in MARKET_CONFIGS.items():
        logger.info(f"=== Scanning {market} ({len(mkt_cfg['symbols'])} instruments, 1H + 10Y 1D) ===")
        bench_1h, _, _ = fetch_1h_4h_and_daily(mkt_cfg["benchmark"], market, mkt_cfg)
        engine = CausalICTEngine(
            StrategyConfig(
                killzone_tz=mkt_cfg["tz"],
                killzone_start=mkt_cfg["killzone_start"],
                killzone_end=mkt_cfg["killzone_end"],
                risk_per_trade=risk_pct,
            )
        )

        for sym in mkt_cfg["symbols"]:
            df_1h, df_4h, df_1d = fetch_1h_4h_and_daily(sym, market, mkt_cfg)
            if len(df_1h) < 260 or len(df_1d) < 205:
                logger.warning(f"Skipping {sym}: insufficient history ({len(df_1h)} 1H / {len(df_1d)} 1D).")
                continue

            corr_arg = None if sym == mkt_cfg["benchmark"] else bench_1h
            feat_df = engine.generate_signals_and_features(df_1h, df_1d, corr_df=corr_arg, mtf_df=df_4h)
            ind_1h = compute_shared_indicators(df_1h, df_1d, is_daily=False)
            ind_1d = compute_shared_indicators(df_1d, df_1d, is_daily=True)

            symbol_features[sym] = feat_df
            symbol_indicators_1h[sym] = ind_1h
            symbol_indicators_1d[sym] = ind_1d
            symbol_markets[sym] = market
            total_1h_bars += len(df_1h)
            total_1d_bars += len(df_1d)
            htf_aligned_bars += int((ind_1h["daily_bias"] != 0).sum())

    if not symbol_features:
        logger.error("No market data could be downloaded. Exiting cleanly.")
        return

    ledger["watched_count"] = len(symbol_features)
    ledger["history_1h_bars"] = total_1h_bars
    ledger["history_daily_bars"] = total_1d_bars

    ml_stats = gatekeeper.fit_on_basket(symbol_features, symbol_markets)
    ledger["last_ml_summary"] = ml_stats
    logger.info(f"Primary ICT + LightGBM Gatekeeper Summary: {ml_stats}")

    alerts: List[str] = []
    cursors = ledger.setdefault("symbol_last_processed_bar", {})
    sub_portfolios = ledger.setdefault("strategy_portfolios", {})
    for sid in STRATEGY_CATALOG:
        sub_portfolios.setdefault(sid, _default_sub_portfolio())

    ict_meta = STRATEGY_CATALOG["ICT_SMC_ML"]
    ict_sub = sub_portfolios["ICT_SMC_ML"]
    ict_bt_trades: List[Dict[str, Any]] = []

    for sym, feat_df in symbol_features.items():
        market = symbol_markets[sym]
        mkt_cfg = MARKET_CONFIGS[market]

        enriched_ict = _enrich_ict_features_for_bt(feat_df, symbol_indicators_1h[sym])
        sym_ict_bt = backtest_strategy_on_symbol(
            enriched_ict, ict_meta, market,
            slippage_bps=mkt_cfg["slippage_bps"],
            fee_bps=mkt_cfg["fee_bps"],
            fixed_fee_inr=mkt_cfg["fixed_fee_inr"],
            risk_inr=risk_inr,
            capital_inr=INITIAL_CAPITAL,
            use_limit_entry=True,
            limit_wait_bars=10,
            symbol=sym,
        )
        ict_bt_trades.extend(sym_ict_bt)

        unseen_bars = get_unseen_bars(sym, feat_df, ledger)
        if unseen_bars.empty:
            continue

        signal_cutoff_ts = feat_df.index[-min(MAX_SIGNAL_CATCHUP_BARS, len(feat_df))]
        for bar_ts, bar in unseen_bars.iterrows():
            closed_rec = update_positions_and_orders(
                sym, market, mkt_cfg, bar, bar_ts, ledger,
                risk_pct, alerts=alerts, feat_df=feat_df, write_csv=True,
                tp1_r=ict_meta.rr_tp1, tp1_frac=ict_meta.tp1_frac,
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
                risk_unit = abs(entry_val - sl_val)
                rr_ratio = abs(tp2_val - entry_val) / risk_unit if risk_unit > 0 else 0.0
                sl_pct = (risk_unit / entry_val) * 100.0 if entry_val > 0 else 0.0
                active_count = len(ledger["open_positions"]) + len(ledger["pending_orders"])
                mkt_count = _count_market_exposure(ledger, market)
                fee_r_est = _estimate_roundtrip_fee_r(entry_val, sl_val, ledger["equity"], risk_pct, mkt_cfg, market=market, used_notional=_portfolio_used_notional(ledger))

                ict_gate_on = gatekeeper.is_gate_active() if hasattr(gatekeeper, "is_gate_active") else (gatekeeper.prob_threshold > 0)
                passes_gate = (win_prob >= gatekeeper.prob_threshold) if ict_gate_on else True
                if passes_gate and fee_r_est <= effective_max_fee_r(ict_meta, market):
                    if active_count < ledger["max_open_positions"] and mkt_count < MAX_PER_MARKET_POSITIONS:
                        sig_status = "APPROVED" if ict_gate_on else "GATE_OFF"
                        ai_line = f"AI Filter: {win_prob:.0%} confidence" if ict_gate_on else "AI Filter: Off (Rules only)"
                        side_lbl = "Buy" if direction == 1 else "Sell"
                        record_raw_signal(
                            ledger, "ICT_SMC_ML", sym, market, bar_ts, direction,
                            win_prob, gatekeeper.prob_threshold, sig_status, entry_val, sl_val, tp2_val,
                        )
                        ledger["pending_orders"][sym] = {
                            "order_type": "LIMIT",
                            "market": market,
                            "created_bar_time": bar_ts.isoformat(),
                            "last_checked_bar": bar_ts.isoformat(),
                            "bars_elapsed": 0,
                            "direction": direction,
                            "entry": entry_val,
                            "sl": sl_val,
                            "tp2": tp2_val,
                            "ai_win_prob": round(win_prob, 3),
                            "gate_active": ict_gate_on,
                        }
                        alerts.append(
                            f"<b>New Order Placed — {html.escape(sym)}</b> ({_mkt_label(market)})\n"
                            f"Action: {side_lbl} Limit at {fmt_price(entry_val)}\n"
                            f"Stop Loss: {fmt_price(sl_val)} | Final Target: {fmt_price(tp2_val)}\n"
                            f"{ai_line}"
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
                            strategy_note=f"{_mkt_label(market)} | {side_lbl} Limit | {'AI ' + f'{win_prob:.0%}' if ict_gate_on else 'Rules Only (AI Off)'}",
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

    ict_sub["equity"] = ledger["equity"]
    ict_sub["open_positions"] = dict(ledger["open_positions"])
    ict_sub["pending_orders"] = dict(ledger["pending_orders"])
    ict_sub["closed_trades"] = ledger["total_closed_trades"]

    bt_trades_1h: Dict[str, List[Dict[str, Any]]] = {"ICT_SMC_ML": ict_bt_trades}
    bt_trades_10y: Dict[str, List[Dict[str, Any]]] = {}
    oof_reports: Dict[str, Optional[Dict[str, Any]]] = {}
    charts_overlays: Dict[str, Dict[str, Dict[str, Any]]] = {sym: {} for sym in symbol_indicators_1h}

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
        bt_trades_1h[sid] = []
        bt_trades_10y[sid] = []

        sym_sig_1h: Dict[str, pd.DataFrame] = {}
        for sym, ind_1h in symbol_indicators_1h.items():
            market = symbol_markets[sym]
            mkt_cfg = MARKET_CONFIGS[market]

            sig_1h = generate_strategy_signals(sid, ind_1h, min_gap=8, market=market, regime_routing=True)
            sym_sig_1h[sym] = sig_1h
            bt_trades_1h[sid].extend(
                backtest_strategy_on_symbol(
                    sig_1h, meta, market,
                    slippage_bps=mkt_cfg["slippage_bps"], fee_bps=mkt_cfg["fee_bps"],
                    fixed_fee_inr=mkt_cfg["fixed_fee_inr"], risk_inr=risk_inr, capital_inr=INITIAL_CAPITAL,
                    max_hold_bars=42, symbol=sym, enforce_fee_gate=True,
                )
            )

            ind_1d = symbol_indicators_1d[sym]
            if len(ind_1d) >= 260:
                sig_1d = generate_strategy_signals(sid, ind_1d, min_gap=5, market=market, regime_routing=True)
                bt_trades_10y[sid].extend(
                    backtest_strategy_on_symbol(
                        sig_1d, meta, market,
                        slippage_bps=mkt_cfg["slippage_bps"], fee_bps=mkt_cfg["fee_bps"],
                        fixed_fee_inr=mkt_cfg["fixed_fee_inr"], risk_inr=risk_inr, capital_inr=INITIAL_CAPITAL,
                        max_hold_bars=25, symbol=sym, enforce_fee_gate=True,
                    )
                )

        sub_ml_model, sub_oof = fit_strategy_ml_gate(bt_trades_1h[sid])
        oof_reports[sid] = sub_oof
        if sub_ml_model is not None and sub_oof and sub_oof.get("threshold") is not None:
            gate_thr = float(sub_oof["threshold"])
        elif sub_ml_model is not None:
            gate_thr = 0.52
        else:
            gate_thr = 0.50

        for sym, sig_1h in sym_sig_1h.items():
            market = symbol_markets[sym]
            mkt_cfg = MARKET_CONFIGS[market]
            unseen = get_unseen_bars(sym, sig_1h, ledger)
            if unseen.empty:
                continue
            cutoff_ts = sig_1h.index[-min(MAX_SIGNAL_CATCHUP_BARS, len(sig_1h))]
            for bar_ts, bar in unseen.iterrows():
                closed = update_positions_and_orders(
                    sym, market, mkt_cfg, bar, bar_ts, pf,
                    risk_per_trade=risk_pct, alerts=None, feat_df=None, write_csv=False,
                    tp1_r=meta.rr_tp1, tp1_frac=meta.tp1_frac,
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
                    ml_prob = predict_ml_prob(sub_ml_model, bar, fallback=float(bar["confidence"]))
                    active_c = len(pf["open_positions"]) + len(pf["pending_orders"])
                    mkt_c = _count_market_exposure(pf, market)
                    fee_r_est = _estimate_roundtrip_fee_r(entry_val, sl_val, pf["equity"], risk_pct, mkt_cfg, market=market, used_notional=_portfolio_used_notional(pf))
                    if ml_prob < gate_thr or fee_r_est > effective_max_fee_r(meta, market):
                        record_raw_signal(ledger, sid, sym, market, bar_ts, direction, ml_prob, gate_thr, "REJECTED", entry_val, sl_val, tp2_val)
                    elif active_c < ledger["max_open_positions"] and mkt_c < MAX_PER_MARKET_POSITIONS:
                        record_raw_signal(ledger, sid, sym, market, bar_ts, direction, ml_prob, gate_thr, "APPROVED", entry_val, sl_val, tp2_val)
                        pf["pending_orders"][sym] = {
                            "order_type": "LIMIT" if meta.use_limit else "MARKET_NEXT_OPEN",
                            "market": market, "created_bar_time": bar_ts.isoformat(),
                            "last_checked_bar": bar_ts.isoformat(), "bars_elapsed": 0,
                            "direction": direction, "entry": round(entry_val, 5),
                            "sl": round(sl_val, 5), "tp2": round(tp2_val, 5),
                            "ai_win_prob": round(ml_prob, 3),
                        }
                    else:
                        record_raw_signal(ledger, sid, sym, market, bar_ts, direction, ml_prob, gate_thr, "SLOT_FULL", entry_val, sl_val, tp2_val)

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

    for sym, ind_1h in symbol_indicators_1h.items():
        cursors[sym] = ind_1h.index[-1].isoformat()

    strat_items: List[Dict[str, Any]] = []
    all_bt_trades_total = 0
    all_bt_wins_total = 0
    day_counts: Dict[str, int] = {"Mon": 0, "Tue": 0, "Wed": 0, "Thu": 0, "Fri": 0, "Sat": 0, "Sun": 0}
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    for sid, meta in STRATEGY_CATALOG.items():
        raw_trades = bt_trades_1h.get(sid, [])
        macro_trades = bt_trades_10y.get(sid, [])
        bt_summary = summarize_backtest_trades(raw_trades, risk_pct=risk_pct, max_cohorts=12)
        # Multi-horizon ML training: 10Y Daily + prior 1H trades strictly before OOF test windows
        ml_filtered = oof_reports[sid] if sid in oof_reports else evaluate_walk_forward_ml_filter(raw_trades)
        all_bt_trades_total += bt_summary["total_trades"]
        all_bt_wins_total += sum(1 for t in raw_trades if t["win"])

        if sid == "ICT_SMC_ML":
            for t in raw_trades:
                try:
                    wd = pd.Timestamp(t["exit_time"]).weekday()
                    day_counts[day_names[wd]] += 1
                except Exception:
                    pass

        if sid == "ICT_SMC_ML":
            macro_10y = {
                "total_trades": 0, "win_rate_pct": 0.0, "profit_factor": 0.0,
                "expectancy_r": 0.0, "net_return_pct": 0.0, "note": "1H intraday model",
            }
            extra_gate = {
                "gate_active": bool(ml_stats.get("gate_active", False)),
                "gate_status": ml_stats.get("gate_status", "GATE_OFF"),
                "active_threshold": ml_stats.get("active_threshold", 0.0),
                "oof_win_rate_pct": ml_stats.get("oof_filtered_win_rate_pct"),
                "oof_approved": ml_stats.get("oof_passed_gate"),
                "oof_total": ml_stats.get("samples"),
            }
        else:
            m10_sum = summarize_backtest_trades(macro_trades, risk_pct=risk_pct, max_cohorts=6)
            macro_10y = {
                "total_trades": m10_sum["total_trades"],
                "win_rate_pct": m10_sum["win_rate_pct"],
                "profit_factor": m10_sum["profit_factor"],
                "expectancy_r": m10_sum["expectancy_r"],
                "net_return_pct": m10_sum["net_return_pct"],
            }
            extra_gate = None

        pf = sub_portfolios[sid]
        gp = float(pf.get("gross_profit", 0.0))
        gl = float(pf.get("gross_loss", 0.0))
        live_closed = int(pf.get("closed_trades", 0))
        live_wins = int(pf.get("wins", 0))
        live_net = round((ledger["equity"] - ledger["initial_capital"]) if sid == "ICT_SMC_ML" else (pf["equity"] - pf["initial_capital"]), 2)

        item = {
            "id": sid,
            "name": meta.name,
            "short_name": meta.short_name,
            "category": meta.category,
            "description": meta.description,
            "color": meta.color,
            "backtest": bt_summary,
            "macro_10y": macro_10y,
            "ml_filtered": ml_filtered,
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
                "recent_trades": pf.get("recent_trades", [])[:6],
            },
        }
        if extra_gate:
            item["oof_gatekeeper"] = extra_gate
        strat_items.append(item)

    strat_items.sort(key=lambda x: x["backtest"]["score"], reverse=True)
    ens_weights = compute_ensemble_weights(strat_items)
    has_edge = any(w > 0.0 for w in ens_weights.values())
    for it in strat_items:
        it["ensemble_weight"] = ens_weights.get(it["id"], 0.0)
    strategies_payload = {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "recommended_id": strat_items[0]["id"] if strat_items else "ICT_SMC_ML",
        "ensemble_status": "ACTIVE" if has_edge else "NO_EDGE",
        "ensemble_weights": ens_weights,
        "weekday_counts": day_counts,
        "history_1h_bars": total_1h_bars,
        "history_daily_bars": total_1d_bars,
        "items": strat_items,
    }

    charts_payload = {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "interval": "1h",
        "symbols": {
            sym: _build_chart_entry(sym, symbol_markets[sym], ind_1h, charts_overlays.get(sym, {}))
            for sym, ind_1h in symbol_indicators_1h.items()
        },
    }

    mkt_counts = {mkt: sum(1 for m in symbol_markets.values() if m == mkt) for mkt in MARKET_CONFIGS}
    live_fills = sum(len(sub_portfolios[sid]["open_positions"]) + sub_portfolios[sid]["closed_trades"] for sid in STRATEGY_CATALOG)
    live_wins_total = sum(sub_portfolios[sid]["wins"] for sid in STRATEGY_CATALOG)
    approved_ict_cnt = int(ml_stats.get("oof_passed_gate", 0) or 0) if ml_stats.get("gate_active") else 0
    approved_sub_cnt = sum(
        int((oof_reports.get(sid) or {}).get("oof_approved") or 0) for sid in EXTRA_STRATEGY_IDS
    )
    live_approved_cnt = sum(
        1 for s in ledger.get("recent_signals", []) if str(s.get("status", "")).upper() == "APPROVED"
    )
    ledger["signal_funnel"] = {
        "candles_scanned": total_1h_bars,
        "htf_aligned": htf_aligned_bars,
        "raw_setups": all_bt_trades_total,
        "approved": approved_ict_cnt + approved_sub_cnt,
        "filled": all_bt_trades_total,
        "wins": all_bt_wins_total,
        "live_signals_approved": live_approved_cnt,
        "live_fills": live_fills,
        "live_wins": live_wins_total,
        "market_counts": mkt_counts,
        "weekday_counts": day_counts,
    }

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
        f"16-strategy cycle complete | Symbols: {len(symbol_indicators_1h)} | "
        f"1H Bars: {total_1h_bars:,} | 10Y 1D Bars: {total_1d_bars:,} | "
        f"Top Ranked: {strategies_payload['recommended_id']} | "
        f"Primary Eq: INR {ledger['equity']:,.2f}"
    )

    if alerts:
        net_pnl = ledger["equity"] - ledger["initial_capital"]
        pnl_pct = (net_pnl / ledger["initial_capital"]) * 100.0 if ledger["initial_capital"] else 0.0
        summary = (
            "<b>ICT Pulse — Trade Update</b>\n\n"
            + "\n\n".join(alerts)
            + f"\n\n<b>Account Balance:</b> ₹{ledger['equity']:,.2f}\n"
            + f"<b>Total P&amp;L:</b> {_fmt_inr_signed(net_pnl)} ({pnl_pct:+.2f}%)"
        )
        send_telegram_alert(summary)


if __name__ == "__main__":
    run_cycle()
