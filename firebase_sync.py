"""Optional Cloud Firestore real-time sync for Firebase Spark (free) tier."""
import csv
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

logger = logging.getLogger("ICT_Global_Paper_Bot")


def _read_trades_csv(trades_csv_path: Path, max_rows: int = 300) -> List[Dict[str, Any]]:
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


def sync_to_firestore(ledger: Dict[str, Any], trades_csv_path: Path) -> bool:
    """
    Pushes the latest ledger and closed trades to Cloud Firestore document `bot_state/live`.
    Requires the `FIREBASE_SERVICE_ACCOUNT` environment variable (service account JSON string).
    Fails gracefully if unset so trading cycles are never interrupted.
    """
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
        trades = _read_trades_csv(trades_csv_path)

        payload = {
            "ledger": ledger,
            "trades": trades,
            "synced_at_utc": datetime.now(timezone.utc).isoformat(),
        }

        db.collection("bot_state").document("live").set(payload)
        logger.info(
            f"Synced live bot state to Cloud Firestore (bot_state/live) | Trades: {len(trades)}"
        )
        return True
    except Exception as exc:
        logger.warning(f"Firestore sync failed (non-fatal): {exc}")
        return False
