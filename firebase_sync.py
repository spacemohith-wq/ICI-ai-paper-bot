"""Cloud Firestore real-time sync for Firebase Spark (free) tier.

Writes up to 3 compact documents under `bot_state/{docId}`:
  - bot_state/live       : ledger, positions, orders, recent_signals, funnel, closed trades
  - bot_state/charts     : compact 1H OHLC + EMA20/EMA50 + overlay levels for multi-chart wall
  - bot_state/strategies : 7-strategy leaderboard, backtest stats, live sub-ledgers, cohorts

Requires `FIREBASE_SERVICE_ACCOUNT` env var; gracefully skips if unset.
"""
import csv
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("ICT_Global_Paper_Bot")
MAX_DOC_BYTES = 850_000  # Safety ceiling below Cloud Firestore's 1 MiB limit


def _read_trades_csv(trades_csv_path: Path, max_rows: int = 250) -> List[Dict[str, Any]]:
    if not trades_csv_path.exists() or trades_csv_path.stat().st_size == 0:
        return []
    rows: List[Dict[str, Any]] = []
    numeric_cols = {
        "direction",
        "entry_price",
        "stop_loss",
        "tp1_price",
        "tp2_price",
        "qty",
        "gross_pnl",
        "fees",
        "net_pnl",
        "r_multiple",
        "equity_after",
    }
    with open(trades_csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            item: Dict[str, Any] = {}
            for k, v in raw.items():
                if k in numeric_cols:
                    try:
                        item[k] = float(v)
                    except (TypeError, ValueError):
                        item[k] = 0.0
                else:
                    item[k] = v
            rows.append(item)
    return rows[-max_rows:]


def _write_doc_safe(db: Any, doc_id: str, payload: Dict[str, Any]) -> bool:
    raw_bytes = len(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    if raw_bytes > MAX_DOC_BYTES:
        logger.warning(
            f"Skipping Firestore doc bot_state/{doc_id}: payload {raw_bytes:,} bytes exceeds safe cap {MAX_DOC_BYTES:,}."
        )
        return False
    db.collection("bot_state").document(doc_id).set(payload)
    logger.info(f"Synced bot_state/{doc_id} ({raw_bytes:,} bytes)")
    return True


def sync_to_firestore(
    ledger: Dict[str, Any],
    trades_csv_path: Path,
    charts_payload: Optional[Dict[str, Any]] = None,
    strategies_payload: Optional[Dict[str, Any]] = None,
) -> bool:
    sa_raw = os.getenv("FIREBASE_SERVICE_ACCOUNT", "").strip()
    if not sa_raw:
        logger.info("FIREBASE_SERVICE_ACCOUNT not set; skipping Firestore sync.")
        return False

    try:
        import firebase_admin
        from firebase_admin import credentials, firestore
    except ImportError:
        logger.warning("firebase-admin not installed; skipping Firestore sync.")
        return False

    try:
        sa_info = json.loads(sa_raw)
        if not firebase_admin._apps:
            cred = credentials.Certificate(sa_info)
            firebase_admin.initialize_app(cred)

        db = firestore.client()
        now_iso = datetime.now(timezone.utc).isoformat()
        trades = _read_trades_csv(trades_csv_path)

        # Keep bot_state/live slim (heavy arrays go to dedicated docs)
        slim_ledger = {
            k: v
            for k, v in ledger.items()
            if k not in {"strategy_portfolios", "strategy_backtest"}
        }
        live_payload = {
            "ledger": slim_ledger,
            "trades": trades,
            "synced_at_utc": now_iso,
        }
        ok = _write_doc_safe(db, "live", live_payload)

        if charts_payload is not None:
            charts_doc = {
                "charts": charts_payload,
                "synced_at_utc": now_iso,
            }
            _write_doc_safe(db, "charts", charts_doc)

        if strategies_payload is not None:
            strat_doc = {
                "strategies": strategies_payload,
                "synced_at_utc": now_iso,
            }
            _write_doc_safe(db, "strategies", strat_doc)

        return ok
    except Exception as exc:
        logger.warning(f"Firestore sync failed (non-fatal): {exc}")
        return False
