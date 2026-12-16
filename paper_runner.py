"""Global multi-market cloud paper-trading runner for scheduled GitHub Actions."""
import csv
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yfinance as yf

from chart_snapshot import send_trade_chart
from feature_engine import CausalICTEngine, StrategyConfig
from ml_filter import PooledWalkForwardGatekeeper

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("ICT_Global_Paper_Bot")

LEDGER_PATH = Path("paper_ledger.json")
TRADES_CSV_PATH = Path("trades.csv")
SCORECARD_PATH = Path("SCORECARD.md")

# 20 high-liquidity instruments across 4 global markets for faster win-rate discovery
MARKET_CONFIGS: Dict[str, Dict[str, Any]] = {
    "INDIA": {
        "symbols": ["RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "TCS.NS", "INFY.NS", "SBIN.NS"],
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
        "symbols": ["AAPL", "MSFT", "NVDA", "AMZN", "META", "TSLA"],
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
        "symbols": ["BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD"],
        "benchmark": "BTC-USD",
        "tz": "UTC",
        "resample_offset": "0min",
        "killzone_start": "07:00",  # London + New York high-liquidity sessions
        "killzone_end": "22:00",
        "slippage_bps": 2.0,
        "fee_bps": 4.0,
        "fixed_fee_inr": 0.0,
    },
    "FOREX": {
        "symbols": ["EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X"],
        "benchmark": "EURUSD=X",
        "tz": "UTC",
        "resample_offset": "0min",
        "killzone_start": "07:00",  # London + New York overlap
        "killzone_end": "21:00",
        "slippage_bps": 1.0,
        "fee_bps": 1.0,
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


def _is_last_bar_still_forming(market: str, last_bar_utc: pd.Timestamp, now_utc: datetime) -> bool:
    """
    Market-aware bar closure check so short closing candles (like NSE Candle 2:
    1:15 PM - 3:30 PM IST) are accepted immediately after market close instead of skipped.
    """
    age_seconds = (now_utc - last_bar_utc.to_pydatetime()).total_seconds()
    if age_seconds >= 4 * 3600:
        return False

    if market == "INDIA":
        now_ist = now_utc.astimezone(ZoneInfo("Asia/Kolkata"))
        bar_ist = last_bar_utc.tz_convert("Asia/Kolkata")
        # If it is already past 15:45 IST (after NSE closing auction), today's final bar is closed
        if bar_ist.date() == now_ist.date() and (now_ist.hour > 15 or (now_ist.hour == 15 and now_ist.minute >= 45)):
            return False
        # If bar is from a previous day, it is definitely closed
        if bar_ist.date() < now_ist.date():
            return False
        return True

    if market == "US":
        now_ny = now_utc.astimezone(ZoneInfo("America/New_York"))
        bar_ny = last_bar_utc.tz_convert("America/New_York")
        if bar_ny.date() == now_ny.date() and (now_ny.hour > 16 or (now_ny.hour == 16 and now_ny.minute >= 5)):
            return False
        if bar_ny.date() < now_ny.date():
            return False
        return True

    # 24/7 Crypto & 24/5 Forex: drop only if the 4-hour candle is still in progress
    return age_seconds < 4 * 3600


def fetch_4h_and_daily(symbol: str, market: str, cfg: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Downloads free 1H (resampled to 4H in market timezone) and Daily bars via Yahoo Finance."""
    try:
        raw_1h = yf.download(symbol, period="729d", interval="1h", progress=False, auto_adjust=True)
        raw_1d = yf.download(symbol, period="5y", interval="1d", progress=False, auto_adjust=True)
    except Exception as exc:
        logger.warning(f"Download failed for {symbol}: {exc}")
        return pd.DataFrame(), pd.DataFrame()

    df_1h = _clean_yf_dataframe(raw_1h)
    df_1d = _clean_yf_dataframe(raw_1d)
    if df_1h.empty or df_1d.empty:
        return pd.DataFrame(), pd.DataFrame()

    df_1h_local = df_1h.copy()
    df_1h_local.index = df_1h_local.index.tz_convert(cfg["tz"])
    df_4h = (
        df_1h_local.resample("4h", origin="start_day", offset=cfg["resample_offset"])
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna()
    )
    df_4h.index = df_4h.index.tz_convert("UTC")

    now_utc = datetime.now(timezone.utc)
    if not df_4h.empty and _is_last_bar_still_forming(market, df_4h.index[-1], now_utc):
        df_4h = df_4h.iloc[:-1]

    return df_4h, df_1d


def calc_leg_fees(notional_inr: float, mkt_cfg: Dict[str, Any]) -> float:
    return (
        notional_inr * (mkt_cfg["slippage_bps"] / 10_000.0)
        + notional_inr * (mkt_cfg["fee_bps"] / 10_000.0)
        + mkt_cfg["fixed_fee_inr"]
    )


def append_trade_csv(record: dict) -> None:
    file_exists = TRADES_CSV_PATH.exists() and TRADES_CSV_PATH.stat().st_size > 0
    fieldnames = [
        "market",
        "symbol",
        "entry_time",
        "exit_time",
        "direction",
        "entry_price",
        "stop_loss",
        "tp1_price",
        "tp2_price",
        "qty",
        "gross_pnl",
        "fees",
        "net_pnl",
        "exit_reason",
        "r_multiple",
        "equity_after",
    ]
    with open(TRADES_CSV_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(record)


def load_ledger() -> dict:
    default_ledger = {
        "initial_capital": 100000.0,
        "equity": 100000.0,
        "risk_per_trade": 0.0075,
        "max_open_positions": 6,
        "pending_orders": {},
        "open_positions": {},
        "last_run_utc": None,
        "total_closed_trades": 0,
        "last_ml_summary": {},
    }
    if not LEDGER_PATH.exists():
        return default_ledger
    with open(LEDGER_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    for k, v in default_ledger.items():
        data.setdefault(k, v)
    return data


def save_ledger(ledger: dict) -> None:
    ledger["last_run_utc"] = datetime.now(timezone.utc).isoformat()
    with open(LEDGER_PATH, "w", encoding="utf-8") as f:
        json.dump(ledger, f, indent=2)


def update_positions_and_orders(
    symbol: str,
    market: str,
    mkt_cfg: Dict[str, Any],
    latest_bar: pd.Series,
    bar_ts: pd.Timestamp,
    ledger: dict,
    alerts: List[str],
    feat_df: Optional[pd.DataFrame] = None,
) -> None:
    high = float(latest_bar["high"])
    low = float(latest_bar["low"])
    ts_str = bar_ts.isoformat()

    # 1. Manage Open Position
    if symbol in ledger["open_positions"]:
        pos = ledger["open_positions"][symbol]
        if pos.get("last_checked_bar") == ts_str:
            return
        pos["last_checked_bar"] = ts_str

        d = pos["direction"]
        entry = pos["entry"]
        risk = pos["initial_risk"]
        be_price = entry + (d * 0.8 * risk)
        tp1_price = entry + (d * 1.2 * risk)
        tp2_price = pos["tp2"]

        if not pos["be_activated"]:
            if (d == 1 and high >= be_price) or (d == -1 and low <= be_price):
                pos["sl"] = entry
                pos["be_activated"] = True
                alerts.append(f"[{market}] Breakeven activated on {symbol} @ {entry:.4g}")

        sl = pos["sl"]
        sl_hit = (d == 1 and low <= sl) or (d == -1 and high >= sl)

        if sl_hit:
            rem_qty = pos["remaining_qty"]
            # Currency-normalized INR P&L via R-based unit sizing
            gross = d * (sl - entry) * rem_qty
            fees = calc_leg_fees(abs(sl * rem_qty), mkt_cfg)
            total_gross = pos["realized_gross"] + gross
            total_fees = pos["realized_fees"] + fees
            net = total_gross - total_fees
            ledger["equity"] = round(ledger["equity"] + net, 2)
            ledger["total_closed_trades"] += 1
            reason = "BE_STOP" if pos["be_activated"] else "STOP_LOSS"

            append_trade_csv(
                {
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
                    "equity_after": ledger["equity"],
                }
            )
            alerts.append(
                f"[{market}] CLOSED {symbol} ({reason}) | Net: INR {net:+.2f} | Equity: INR {ledger['equity']:,.2f}"
            )
            del ledger["open_positions"][symbol]
            return

        # Partial TP1 (80% at 1:1.2 R:R)
        if not pos["tp1_hit"]:
            tp1_hit = (d == 1 and high >= tp1_price) or (d == -1 and low <= tp1_price)
            if tp1_hit:
                tp1_qty = pos["total_qty"] * 0.80
                pos["realized_gross"] += d * (tp1_price - entry) * tp1_qty
                pos["realized_fees"] += calc_leg_fees(abs(tp1_price * tp1_qty), mkt_cfg)
                pos["remaining_qty"] -= tp1_qty
                pos["tp1_hit"] = True
                pos["sl"] = entry
                pos["be_activated"] = True
                alerts.append(f"[{market}] TP1 HIT (80%) on {symbol} @ {tp1_price:.4g}; runner SL at BE")

        # Final TP2 Runner (20%)
        if pos["tp1_hit"]:
            tp2_hit = (d == 1 and high >= tp2_price) or (d == -1 and low <= tp2_price)
            if tp2_hit:
                rem_qty = pos["remaining_qty"]
                gross_tp2 = d * (tp2_price - entry) * rem_qty
                fees_tp2 = calc_leg_fees(abs(tp2_price * rem_qty), mkt_cfg)
                total_gross = pos["realized_gross"] + gross_tp2
                total_fees = pos["realized_fees"] + fees_tp2
                net = total_gross - total_fees
                ledger["equity"] = round(ledger["equity"] + net, 2)
                ledger["total_closed_trades"] += 1

                append_trade_csv(
                    {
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
                        "equity_after": ledger["equity"],
                    }
                )
                alerts.append(
                    f"[{market}] TP2 RUNNER HIT on {symbol} | Net: INR {net:+.2f} | Equity: INR {ledger['equity']:,.2f}"
                )
                del ledger["open_positions"][symbol]
        return

    # 2. Manage Pending Limit Order
    if symbol in ledger["pending_orders"]:
        order = ledger["pending_orders"][symbol]
        if order.get("last_checked_bar") == ts_str:
            return
        order["last_checked_bar"] = ts_str
        order["bars_elapsed"] += 1

        d = order["direction"]
        limit_px = order["entry"]
        sl_px = order["sl"]

        invalidated = (d == 1 and low <= sl_px) or (d == -1 and high >= sl_px)
        expired = order["bars_elapsed"] > 8

        if invalidated or expired:
            reason = "invalidated" if invalidated else "expired after 8 bars"
            alerts.append(f"[{market}] CANCELLED limit on {symbol} ({reason})")
            del ledger["pending_orders"][symbol]
            return

        filled = (d == 1 and low <= limit_px) or (d == -1 and high >= limit_px)
        if filled:
            risk_per_unit = abs(limit_px - sl_px)
            risk_dollars = ledger["equity"] * ledger["risk_per_trade"]
            # Exact fractional unit sizing so every market risks exactly 0.75% of INR equity
            qty = round(risk_dollars / risk_per_unit, 6)
            entry_fee = calc_leg_fees(abs(limit_px * qty), mkt_cfg)

            ledger["open_positions"][symbol] = {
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
            alerts.append(
                f"[{market}] FILLED {'LONG' if d == 1 else 'SHORT'} {symbol} @ {limit_px:.4g} | "
                f"SL: {sl_px:.4g} | Risk: INR {risk_dollars:.0f}"
            )
            if feat_df is not None and not feat_df.empty:
                ai_prob = order.get("ai_win_prob", 0.0)
                send_trade_chart(
                    df=feat_df,
                    symbol=symbol,
                    side="LONG" if d == 1 else "SHORT",
                    entry=limit_px,
                    sl=sl_px,
                    tp=order["tp2"],
                    balance=ledger["equity"],
                    strategy_note=f"[{market}] FILLED | ICT Sweep+IFVG (AI {ai_prob:.0%})",
                )
            del ledger["pending_orders"][symbol]


def write_scorecard(ledger: dict, ml_stats: Dict[str, Any]) -> None:
    """Generates a clean mobile-friendly SCORECARD.md showing live & historical win rates."""
    lines = [
        "# ICT + LightGBM Global Paper-Trading Scorecard",
        "",
        f"**Last Updated (UTC):** `{ledger.get('last_run_utc', 'N/A')}`  ",
        f"**Virtual Account Balance:** `INR {ledger['equity']:,.2f}` (Started at `INR {ledger['initial_capital']:,.2f}`)",
        "",
        "---",
        "",
        "## 1. Live Paper-Trading Performance",
        "",
    ]

    if TRADES_CSV_PATH.exists() and TRADES_CSV_PATH.stat().st_size > 0:
        tdf = pd.read_csv(TRADES_CSV_PATH)
    else:
        tdf = pd.DataFrame()

    if tdf.empty:
        lines.append(
            f"- **Closed Paper Trades:** `0` *(Open Positions: {len(ledger['open_positions'])} | Pending Limits: {len(ledger['pending_orders'])})*"
        )
        lines.append("- *Live win rate will populate automatically as soon as the first simulated trade closes.*")
    else:
        wins = tdf[tdf["net_pnl"] > 0]
        losses = tdf[tdf["net_pnl"] < 0]
        wr = (len(wins) / len(tdf)) * 100.0
        gp = wins["net_pnl"].sum()
        gl = abs(losses["net_pnl"].sum())
        pf = f"{gp / gl:.2f}" if gl > 0 else "Inf"
        total_pnl = tdf["net_pnl"].sum()

        lines.extend([
            "| Metric | Value |",
            "| :--- | :--- |",
            f"| Total Closed Trades | **{len(tdf)}** |",
            f"| Live Win Rate | **{wr:.1f}%** ({len(wins)}W / {len(tdf) - len(wins)}L) |",
            f"| Profit Factor | **{pf}** |",
            f"| Total Net P&L | **INR {total_pnl:+,.2f}** |",
            f"| Open / Pending | **{len(ledger['open_positions'])} Open / {len(ledger['pending_orders'])} Pending** |",
            "",
            "### Live Win Rate by Market",
            "",
            "| Market | Trades | Win Rate | Net P&L (INR) |",
            "| :--- | :---: | :---: | :---: |",
        ])
        for mkt, grp in tdf.groupby("market"):
            m_wr = (grp["net_pnl"] > 0).mean() * 100.0
            lines.append(f"| {mkt} | {len(grp)} | {m_wr:.1f}% | {grp['net_pnl'].sum():+,.2f} |")

    lines.extend([
        "",
        "---",
        "",
        "## 2. Historical AI Walk-Forward Backtest (2-Year Global Data)",
        "",
        "*Out-of-sample test across India, US, Crypto, and Forex (strict zero-lookahead):*",
        "",
    ])

    if ml_stats.get("status") == "trained":
        lines.extend([
            f"- **Total Historical Setups Evaluated:** `{ml_stats.get('samples', 0)}`",
            f"- **Baseline Out-of-Sample Win Rate (Rules Only):** `{ml_stats.get('oof_baseline_win_rate_pct', 'N/A')}%`",
            f"- **AI-Approved Win Rate (`P(Win) >= 68%`):** `{ml_stats.get('oof_filtered_win_rate_pct', 'N/A')}%` (`{ml_stats.get('oof_passed_gate', 0)}` approved out of `{ml_stats.get('oof_total_setups', 0)}`)",
            "",
        ])
        by_mkt = ml_stats.get("oof_by_market", {})
        if by_mkt:
            lines.extend([
                "| Market | OOF Setups | Rules-Only Win Rate | AI-Approved Trades | AI Win Rate |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ])
            for mkt, info in by_mkt.items():
                ai_wr = f"{info['ai_wr_pct']}%" if info["ai_wr_pct"] is not None else "—"
                lines.append(
                    f"| {mkt} | {info['oof_setups']} | {info['baseline_wr_pct']}% | {info['ai_approved']} | {ai_wr} |"
                )
    else:
        lines.append(f"- *AI Status:* `{ml_stats}`")

    lines.extend([
        "",
        "---",
        "",
        "## 3. Currently Active Paper Positions & Pending Orders",
        "",
        f"- **Open Positions ({len(ledger['open_positions'])}):** `{list(ledger['open_positions'].keys()) or 'None'}`",
        f"- **Pending Limit Orders ({len(ledger['pending_orders'])}):** `{list(ledger['pending_orders'].keys()) or 'None'}`",
        "",
    ])

    SCORECARD_PATH.write_text("\n".join(lines), encoding="utf-8")


def run_cycle() -> None:
    ledger = load_ledger()
    gatekeeper = PooledWalkForwardGatekeeper(prob_threshold=0.68)

    symbol_features: Dict[str, pd.DataFrame] = {}
    symbol_markets: Dict[str, str] = {}

    for market, mkt_cfg in MARKET_CONFIGS.items():
        logger.info(f"=== Scanning {market} market ===")
        bench_4h, _ = fetch_4h_and_daily(mkt_cfg["benchmark"], market, mkt_cfg)
        engine = CausalICTEngine(
            StrategyConfig(
                killzone_tz=mkt_cfg["tz"],
                killzone_start=mkt_cfg["killzone_start"],
                killzone_end=mkt_cfg["killzone_end"],
                risk_per_trade=ledger["risk_per_trade"],
            )
        )

        for sym in mkt_cfg["symbols"]:
            df_4h, df_1d = fetch_4h_and_daily(sym, market, mkt_cfg)
            if len(df_4h) < 120 or len(df_1d) < 220:
                logger.warning(f"Skipping {sym}: insufficient candle history ({len(df_4h)} 4H / {len(df_1d)} 1D).")
                continue
            corr_arg = None if sym == mkt_cfg["benchmark"] else bench_4h
            symbol_features[sym] = engine.generate_signals_and_features(df_4h, df_1d, corr_df=corr_arg)
            symbol_markets[sym] = market

    if not symbol_features:
        logger.error("No market data could be downloaded. Exiting cleanly.")
        return

    ml_stats = gatekeeper.fit_on_basket(symbol_features, symbol_markets)
    ledger["last_ml_summary"] = ml_stats
    logger.info(f"Global LightGBM Walk-Forward Summary: {ml_stats}")

    alerts: List[str] = []

    for sym, feat_df in symbol_features.items():
        market = symbol_markets[sym]
        mkt_cfg = MARKET_CONFIGS[market]
        latest_bar = feat_df.iloc[-1]
        bar_ts = feat_df.index[-1]

        update_positions_and_orders(
            sym, market, mkt_cfg, latest_bar, bar_ts, ledger, alerts, feat_df=feat_df
        )

        active_count = len(ledger["open_positions"]) + len(ledger["pending_orders"])
        if (
            int(latest_bar["signal"]) != 0
            and sym not in ledger["open_positions"]
            and sym not in ledger["pending_orders"]
            and active_count < ledger["max_open_positions"]
        ):
            win_prob = gatekeeper.predict_probability(latest_bar)
            direction = int(latest_bar["signal"])
            logger.info(
                f"Raw signal on [{market}] {sym} ({bar_ts}) | Dir={direction} | AI P(Win)={win_prob:.3f}"
            )

            if win_prob >= gatekeeper.prob_threshold:
                entry_val = round(float(latest_bar["limit_entry"]), 5)
                sl_val = round(float(latest_bar["stop_loss"]), 5)
                tp2_val = round(float(latest_bar["tp2_target"]), 5)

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
                    f"[{market}] NEW LIMIT: {'BUY' if direction == 1 else 'SELL'} {sym} @ "
                    f"{entry_val:.4g} | SL: {sl_val:.4g} | "
                    f"AI Win Prob: {win_prob:.1%}"
                )
                send_trade_chart(
                    df=feat_df,
                    symbol=sym,
                    side="BUY" if direction == 1 else "SELL",
                    entry=entry_val,
                    sl=sl_val,
                    tp=tp2_val,
                    balance=ledger["equity"],
                    strategy_note=f"[{market}] NEW LIMIT | ICT Sweep+IFVG (AI {win_prob:.0%})",
                )

    save_ledger(ledger)
    write_scorecard(ledger, ml_stats)

    logger.info(
        f"Global cycle complete | Virtual Equity: INR {ledger['equity']:,.2f} | "
        f"Open: {len(ledger['open_positions'])} | Pending: {len(ledger['pending_orders'])}"
    )

    if alerts:
        net_pnl = ledger["equity"] - ledger["initial_capital"]
        pnl_pct = (net_pnl / ledger["initial_capital"]) * 100.0 if ledger["initial_capital"] else 0.0
        summary = (
            "*ICT + LightGBM Global Paper Bot*\n"
            + "\n".join(f"- {a}" for a in alerts)
            + f"\n\n*Balance:* `INR {ledger['equity']:,.2f}` | *Total P&L:* `INR {net_pnl:+,.2f} ({pnl_pct:+.2f}%)`"
        )
        logger.info("\n" + summary)
        send_telegram_alert(summary)


if __name__ == "__main__":
    run_cycle()
