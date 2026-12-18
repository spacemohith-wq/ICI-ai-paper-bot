"""Zero-cost, no-Demat live WebSocket relay for ICT Pulse.

Connects to Yahoo Finance's public WebSocket streamer via yfinance.AsyncWebSocket
(wss://streamer.finance.yahoo.com/?version=2) and rebroadcasts normalized JSON
ticks over /ws to the ICT Pulse dashboard's "Private Broker Relay WS URL" field.

No broker API keys, Demat account, or paid subscriptions required.

Run locally / Termux / Pentium PC:
    pip install -r requirements_relay.txt
    python free_relay.py

Optional public HTTPS/WSS tunnel (zero cost, no account):
    cloudflared tunnel --url http://localhost:8000
    -> paste wss://<random>.trycloudflare.com/ws into Dashboard Settings
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Set

import yfinance as yf
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("ICT_Free_Relay")

# All 26 non-Binance symbols (the 6 Crypto pairs already stream directly from Binance WS in index.html).
# Override anytime with env var RELAY_SYMBOLS="RELIANCE.NS,TCS.NS,GC=F,..."
DEFAULT_SYMBOLS: List[str] = [
    # India NSE (8)
    "RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "TCS.NS",
    "INFY.NS", "SBIN.NS", "LT.NS", "ITC.NS",
    # US Equities & ETFs (8)
    "AAPL", "MSFT", "NVDA", "AMZN", "META", "TSLA", "SPY", "QQQ",
    # Forex (6)
    "EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X", "USDCAD=X", "USDCHF=X",
    # Metals & Energy (4)
    "GC=F", "SI=F", "CL=F", "GLD",
]


def _load_symbols() -> List[str]:
    raw = os.getenv("RELAY_SYMBOLS", "").strip()
    if not raw:
        return list(DEFAULT_SYMBOLS)
    return [s.strip() for s in raw.split(",") if s.strip()]


SYMBOLS: List[str] = _load_symbols()
clients: Set[WebSocket] = set()
latest_ticks: Dict[str, Dict[str, Any]] = {}
upstream_connected: bool = False
last_tick_ms: int = 0


def normalize_yf_message(msg: Dict[str, Any]) -> Dict[str, Any] | None:
    """Converts a decoded yfinance PricingData dict into ICT Pulse relay tick format."""
    if not isinstance(msg, dict):
        return None
    sym = msg.get("id")
    raw_px = msg.get("price")
    if not sym or raw_px is None:
        return None
    try:
        px = float(raw_px)
    except (TypeError, ValueError):
        return None
    if px <= 0:
        return None

    raw_ts = msg.get("time")
    try:
        ts_val = int(raw_ts) if raw_ts is not None else int(time.time() * 1000)
        ts_ms = ts_val * 1000 if ts_val < 100_000_000_000 else ts_val
    except (TypeError, ValueError):
        ts_ms = int(time.time() * 1000)

    tick: Dict[str, Any] = {
        "sym": str(sym),
        "px": round(px, 6),
        "ts": ts_ms,
    }
    chg_pct = msg.get("change_percent")
    if chg_pct is not None:
        try:
            tick["chg_pct"] = round(float(chg_pct), 4)
        except (TypeError, ValueError):
            pass
    vol = msg.get("day_volume")
    if vol is not None:
        try:
            tick["vol"] = int(float(vol))
        except (TypeError, ValueError):
            pass
    return tick


async def broadcast(payload: Dict[str, Any]) -> None:
    if not clients:
        return
    dead: List[WebSocket] = []
    text = json.dumps(payload, separators=(",", ":"))
    for ws in list(clients):
        try:
            await ws.send_text(text)
        except Exception:
            dead.append(ws)
    for ws in dead:
        clients.discard(ws)


async def upstream_loop() -> None:
    global upstream_connected, last_tick_ms
    retry = 0
    loop = asyncio.get_running_loop()

    def on_message(msg: Dict[str, Any]) -> None:
        global last_tick_ms
        tick = normalize_yf_message(msg)
        if not tick:
            return
        latest_ticks[tick["sym"]] = tick
        last_tick_ms = tick["ts"]
        loop.create_task(broadcast(tick))

    while True:
        try:
            logger.info("Connecting to Yahoo Finance AsyncWebSocket (%d symbols)...", len(SYMBOLS))
            async with yf.AsyncWebSocket(verbose=False) as ws:
                await ws.subscribe(SYMBOLS)
                upstream_connected = True
                retry = 0
                logger.info("Upstream connected and subscribed.")
                await ws.listen(on_message)
        except asyncio.CancelledError:
            upstream_connected = False
            logger.info("Upstream listener stopped.")
            raise
        except Exception as exc:
            upstream_connected = False
            wait = min(30, 3 * (2 ** min(retry, 4)))
            retry += 1
            logger.warning("Upstream error: %s — reconnecting in %ss", exc, wait)
            await asyncio.sleep(wait)


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(upstream_loop())
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


app = FastAPI(title="ICT Pulse Free Relay", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET"],
    allow_headers=["*"],
)


@app.get("/")
@app.get("/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "upstream_connected": upstream_connected,
        "clients": len(clients),
        "symbols_subscribed": len(SYMBOLS),
        "symbols_cached": len(latest_ticks),
        "last_tick_utc": (
            datetime.fromtimestamp(last_tick_ms / 1000.0, tz=timezone.utc).isoformat()
            if last_tick_ms else None
        ),
    }


@app.get("/ticks")
async def ticks_snapshot() -> Dict[str, Any]:
    return {"ticks": list(latest_ticks.values())}


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()
    clients.add(websocket)
    logger.info("Dashboard client connected (%d total).", len(clients))
    try:
        # Push cached snapshot immediately so cards populate without waiting for next trade
        if latest_ticks:
            await websocket.send_text(
                json.dumps({"ticks": list(latest_ticks.values())}, separators=(",", ":"))
            )
        while True:
            # Wait for client keepalive/messages or disconnect
            try:
                await asyncio.wait_for(websocket.receive_text(), timeout=25.0)
            except asyncio.TimeoutError:
                await websocket.send_text(json.dumps({"type": "ping", "ts": int(time.time() * 1000)}))
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.debug("Client socket closed: %s", exc)
    finally:
        clients.discard(websocket)
        logger.info("Dashboard client disconnected (%d total).", len(clients))


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
