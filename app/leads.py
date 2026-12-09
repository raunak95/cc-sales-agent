"""Lead capture and callback scheduling (SQLite + calendar invite by email)."""
from __future__ import annotations

import logging
import os
import smtplib
import sqlite3
import uuid
from datetime import datetime, timedelta
from email.message import EmailMessage
from pathlib import Path
from zoneinfo import ZoneInfo

log = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")
DB_PATH = Path(os.getenv("DATA_DIR", Path(__file__).resolve().parent.parent / "data")) / "leads.db"


def _db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute(
        """CREATE TABLE IF NOT EXISTS leads (
            id TEXT PRIMARY KEY, created_at TEXT, kind TEXT, session_id TEXT,
            name TEXT, phone TEXT, email TEXT, city TEXT, employment TEXT, monthly_income TEXT,
            card TEXT, callback_at TEXT, notes TEXT, email_status TEXT)"""
    )
    return con


def save_lead(kind: str, session_id: str, **fields) -> str:
    ref = ("APP-" if kind == "application" else "CB-") + uuid.uuid4().hex[:8].upper()
    cols = ["name", "phone", "email", "city", "employment", "monthly_income", "card", "callback_at", "notes", "email_status"]
    with _db() as con:
        con.execute(
            f"INSERT INTO leads (id, created_at, kind, session_id, {', '.join(cols)}) VALUES (?, ?, ?, ?, {', '.join('?' * len(cols))})",
            [ref, datetime.now(IST).isoformat(timespec="seconds"), kind, session_id] + [fields.get(c) for c in cols],
        )
    return ref


def update_email_status(ref: str, status: str) -> None:
    with _db() as con:
        con.execute("UPDATE leads SET email_status=? WHERE id=?", (status, ref))


def list_leads(limit: int = 200) -> list[dict]:
    with _db() as con:
        return [dict(r) for r in con.execute("SELECT * FROM leads ORDER BY created_at DESC LIMIT ?", (limit,))]


def parse_callback_time(value: str) -> datetime:
    """Parse an ISO-8601 datetime; naive values are treated as IST."""
    dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=IST)
    return dt.astimezone(IST)


def build_ics(ref: str, start: datetime, summary: str, description: str, organizer: str, attendee: str) -> str:
    end = start + timedelta(minutes=30)
    fmt = lambda d: d.astimezone(ZoneInfo("UTC")).strftime("%Y%m%dT%H%M%SZ")  # noqa: E731
    desc = description.replace("\\", "\\\\").replace("\n", "\\n").replace(",", "\\,").replace(";", "\\;")
    return "\r\n".join([
        "BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//HDFC Card Sales Voice Agent//EN", "METHOD:REQUEST",
        "BEGIN:VEVENT",
        f"UID:{ref}@hdfc-card-agent",
        f"DTSTAMP:{fmt(datetime.now(IST))}",
        f"DTSTART:{fmt(start)}",
        f"DTEND:{fmt(end)}",
        f"SUMMARY:{summary}",
        f"DESCRIPTION:{desc}",
        f"ORGANIZER;CN=HDFC Card Voice Agent:mailto:{organizer}",
        f"ATTENDEE;CN=Card Specialist;ROLE=REQ-PARTICIPANT;RSVP=TRUE:mailto:{attendee}",
        "STATUS:CONFIRMED", "END:VEVENT", "END:VCALENDAR", "",
    ])


def send_callback_invite(ref: str, start: datetime, lead: dict) -> str:
    """Email a calendar invite for the callback to the sales specialist. Returns a status string."""
    to_addr = os.getenv("SALES_TEAM_EMAIL", "raunak95@gmail.com")
    host, user, pwd = os.getenv("SMTP_HOST"), os.getenv("SMTP_USER"), os.getenv("SMTP_PASSWORD")
    if not (host and user and pwd):
        log.warning("SMTP not configured; callback %s saved but no invite sent", ref)
        return "saved (SMTP not configured, invite not emailed)"

    when = start.strftime("%A, %d %B %Y at %I:%M %p IST")
    summary = f"Credit card callback: {lead.get('name') or 'Customer'} ({lead.get('card') or 'card enquiry'})"
    body = (
        f"A customer asked the HDFC Bank credit card voice agent for a callback.\n\n"
        f"Reference: {ref}\nWhen: {when}\nName: {lead.get('name')}\nPhone: {lead.get('phone')}\n"
        f"Email: {lead.get('email') or '-'}\nCity: {lead.get('city') or '-'}\n"
        f"Employment: {lead.get('employment') or '-'}\nMonthly income: {lead.get('monthly_income') or '-'}\n"
        f"Card of interest: {lead.get('card') or '-'}\nNotes: {lead.get('notes') or '-'}\n"
    )
    msg = EmailMessage()
    msg["Subject"] = summary
    msg["From"] = os.getenv("SMTP_FROM", user)
    msg["To"] = to_addr
    msg.set_content(body)
    ics = build_ics(ref, start, summary, body, msg["From"], to_addr)
    msg.add_attachment(ics.encode(), maintype="text", subtype="calendar", filename="callback.ics",
                       params={"method": "REQUEST"})
    try:
        port = int(os.getenv("SMTP_PORT", "587"))
        with smtplib.SMTP(host, port, timeout=20) as s:
            s.starttls()
            s.login(user, pwd)
            s.send_message(msg)
        return f"invite emailed to {to_addr}"
    except Exception as exc:  # never break the conversation because email failed
        log.exception("failed to send invite for %s", ref)
        return f"saved (email failed: {type(exc).__name__})"
