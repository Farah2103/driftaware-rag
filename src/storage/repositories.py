"""SQLite repository for interactions and campaign records."""
import json
import re

from src.storage.database import Database, StorageError


def _id(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing {field}")
    return value


def _dump(value):
    if not isinstance(value, dict):
        raise ValueError("Expected a record dictionary")
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def redact(value):
    """Basic redaction of common identifiers. Not a complete anonymizer."""
    if isinstance(value, str):
        value = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", "[REDACTED_EMAIL]", value)
        value = re.sub(r"(?<!\w)\+?\d[\d ()-]{7,}\d(?!\w)",
                       lambda m: "[REDACTED_PHONE]" if sum(c.isdigit() for c in m.group()) >= 10
                       else m.group(), value)
        value = re.sub(r"(?i)\b(?:sk-[a-z0-9_-]{16,}|AIza[a-z0-9_-]{25,})", "[REDACTED_KEY]", value)
        return value
    if isinstance(value, list):
        return [redact(v) for v in value]
    if isinstance(value, dict):
        return {k: ("[REDACTED]" if str(k).lower() in {
            "api_key", "gemini_api_key", "mistral_api_key", "authorization", "password", "token"
        } else redact(v)) for k, v in value.items()}
    return value


class Repository:
    def __init__(self, database: Database):
        self.db = database

    def save_interaction(self, record: dict) -> None:
        # Keep document identifiers, scores and citations for offline metrics.
        # Store redacted text; remove retrieved passage bodies from persisted hits.
        data = dict(record)
        data["retrieved_documents"] = [
            {k: v for k, v in h.items() if k != "text"}
            for h in record.get("retrieved_documents", [])
        ]
        data = redact(data)
        rid = _id(data.get("request_id"), "request_id")
        timestamp = _id(data.get("timestamp"), "timestamp")
        week = data.get("week")
        if week is not None and (type(week) is not int or week < 1):
            raise ValueError("Invalid week")
        payload = _dump(data)
        with self.db.connection() as conn:
            # Repeated identical requests are safe; conflicting IDs are rejected.
            conn.execute("""INSERT INTO interactions
                (request_id,campaign_id,week,query_id,timestamp,payload)
                VALUES (?,?,?,?,?,?) ON CONFLICT(request_id) DO NOTHING""",
                (rid, data.get("campaign_id"), week, data.get("query_id"), timestamp, payload))
            old = conn.execute("SELECT payload FROM interactions WHERE request_id=?", (rid,)).fetchone()
            if old["payload"] != payload:
                raise StorageError("Conflicting request_id")

    def list_interactions(self, *, campaign_id=None, week=None, limit=1000) -> list[dict]:
        if type(limit) is not int or not 1 <= limit <= 10000:
            raise ValueError("Invalid limit")
        clauses, values = [], []
        if campaign_id is not None:
            clauses.append("campaign_id=?")
            values.append(campaign_id)
        if week is not None:
            clauses.append("week=?")
            values.append(week)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        with self.db.connection() as conn:
            rows = conn.execute("SELECT payload FROM interactions" + where +
                                " ORDER BY timestamp DESC, request_id DESC LIMIT ?", (*values, limit)).fetchall()
        return [json.loads(r["payload"]) for r in rows]

    def save_campaign(self, campaign: dict) -> None:
        cid = _id(campaign.get("campaign_id"), "campaign_id")
        with self.db.connection() as conn:
            conn.execute("INSERT INTO campaigns VALUES (?,?) ON CONFLICT(campaign_id) "
                         "DO UPDATE SET payload=excluded.payload", (cid, _dump(redact(campaign))))

    def get_campaign(self, campaign_id: str) -> dict | None:
        with self.db.connection() as conn:
            row = conn.execute("SELECT payload FROM campaigns WHERE campaign_id=?", (campaign_id,)).fetchone()
        return json.loads(row["payload"]) if row else None

    def save_report(self, report: dict) -> None:
        cid = _id(report.get("campaign_id"), "campaign_id")
        week, phase = report.get("week"), report.get("phase")
        if type(week) is not int or week < 1 or phase not in ("normal", "before", "after"):
            raise ValueError("Invalid report week or phase")
        with self.db.connection() as conn:
            conn.execute("INSERT INTO weekly_reports VALUES (?,?,?,?) "
                         "ON CONFLICT(campaign_id,week,phase) DO UPDATE SET payload=excluded.payload",
                         (cid, week, phase, _dump(redact(report))))

    def list_reports(self, *, campaign_id=None) -> list[dict]:
        return self._list("weekly_reports", campaign_id, "campaign_id, week, phase")

    def save_alerts(self, alerts: list[dict]) -> None:
        rows = [(_id(a.get("alert_id"), "alert_id"), a.get("campaign_id"), _dump(redact(a)))
                for a in alerts]
        with self.db.connection() as conn:
            conn.executemany("INSERT INTO alerts VALUES (?,?,?) ON CONFLICT(alert_id) "
                             "DO UPDATE SET campaign_id=excluded.campaign_id,payload=excluded.payload", rows)

    def list_alerts(self, *, campaign_id=None) -> list[dict]:
        return self._list("alerts", campaign_id, "alert_id")

    def save_remediation(self, result: dict) -> None:
        rid = _id(result.get("remediation_id"), "remediation_id")
        with self.db.connection() as conn:
            conn.execute("INSERT INTO remediations VALUES (?,?,?) ON CONFLICT(remediation_id) "
                         "DO UPDATE SET campaign_id=excluded.campaign_id,payload=excluded.payload",
                         (rid, result.get("campaign_id"), _dump(redact(result))))

    def _list(self, table, campaign_id, order):
        # table and order are internal constants, never request parameters.
        where, args = (" WHERE campaign_id=?", (campaign_id,)) if campaign_id is not None else ("", ())
        with self.db.connection() as conn:
            rows = conn.execute(f"SELECT payload FROM {table}{where} ORDER BY {order}", args).fetchall()
        return [json.loads(r["payload"]) for r in rows]

    def set_state(self, key: str, value) -> None:
        payload = json.dumps(redact(value), ensure_ascii=False, allow_nan=False)
        with self.db.connection() as conn:
            conn.execute("INSERT INTO system_state VALUES (?,?) ON CONFLICT(key) "
                         "DO UPDATE SET payload=excluded.payload", (_id(key, "key"), payload))

    def get_state(self, key: str):
        with self.db.connection() as conn:
            row = conn.execute("SELECT payload FROM system_state WHERE key=?", (key,)).fetchone()
        return json.loads(row["payload"]) if row else None
