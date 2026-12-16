import io
import os
import matplotlib
matplotlib.use("Agg")  # Required for headless GitHub Actions runners
import mplfinance as mpf
import pandas as pd
import requests


def send_trade_chart(
    df: pd.DataFrame,
    symbol: str,
    side: str,
    entry: float,
    sl: float,
    tp: float,
    balance: float,
    strategy_note: str = "ICT + LightGBM Setup",
    sweep_level: float = None,
    candles: int = 80,
) -> bool:
    """Renders a dark-mode candlestick chart with trade levels and sends it to Telegram."""
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print("[chart_snapshot] Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID.")
        return False

    try:
        plot_df = df.copy()

        # Flatten MultiIndex columns if fetched via newer yfinance versions
        if isinstance(plot_df.columns, pd.MultiIndex):
            plot_df.columns = plot_df.columns.get_level_values(0)

        # Standardize column names for mplfinance
        rename_map = {c: c.capitalize() for c in plot_df.columns}
        plot_df = plot_df.rename(columns=rename_map)

        if not isinstance(plot_df.index, pd.DatetimeIndex):
            plot_df.index = pd.to_datetime(plot_df.index)

        # Compute 200 EMA before slicing to the recent window
        ema200 = plot_df["Close"].ewm(span=200, adjust=False).mean()
        plot_df = plot_df.tail(candles)
        ema200 = ema200.tail(candles)

        # Prepare horizontal trade levels
        hlines_vals = [entry, sl, tp]
        hlines_colors = ["#00BFFF", "#FF4C4C", "#00E676"]  # Cyan=Entry, Red=SL, Green=TP
        hlines_styles = ["--", "-", "-"]

        if sweep_level is not None:
            hlines_vals.append(sweep_level)
            hlines_colors.append("#FFD700")  # Gold=Liquidity Sweep
            hlines_styles.append(":")

        addplots = [
            mpf.make_addplot(ema200, color="#FFA726", width=1.4, label="200 EMA")
        ]

        buf = io.BytesIO()
        mpf.plot(
            plot_df,
            type="candle",
            style="nightclouds",
            title=f"\n{symbol} | {side.upper()} | {strategy_note}",
            ylabel="Price",
            addplot=addplots,
            hlines=dict(
                hlines=hlines_vals,
                colors=hlines_colors,
                linestyle=hlines_styles,
                linewidths=1.2,
            ),
            volume="Volume" in plot_df.columns and plot_df["Volume"].sum() > 0,
            savefig=dict(fname=buf, dpi=140, bbox_inches="tight"),
            tight_layout=True,
        )
        buf.seek(0)

        caption = (
            f"ORDER PLACED: {symbol} ({side.upper()})\n"
            f"Strategy: {strategy_note}\n"
            f"Entry: {entry:.4f}\n"
            f"SL: {sl:.4f} | TP: {tp:.4f}\n"
            f"Virtual Balance: INR {balance:,.2f}"
        )

        url = f"https://api.telegram.org/bot{token}/sendPhoto"
        response = requests.post(
            url,
            data={"chat_id": chat_id, "caption": caption},
            files={"photo": (f"{symbol}_chart.png", buf, "image/png")},
            timeout=20,
        )
        response.raise_for_status()
        return True

    except Exception as exc:
        print(f"[chart_snapshot] Failed to send chart for {symbol}: {exc}")
        return False
