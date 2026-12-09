"""Lead capture and callback scheduling (Redis or SQLite + calendar invite by email)."""
from __future__ import annotations

import json
import logging
import os
import smtplib
import sqlite3
import uuid
from datetime import datetime, timedelta
from email.message import EmailMessage
from zoneinfo import ZoneInfo

from . import storage

log = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")
COLS = ["name", "phone", "email", "city", "employment", "monthly_income", "card", "callback_at", "notes", "email_status"]
REDIS_LIST = "cardagent:leads"
REDIS_HASH = "cardagent:lead:"


def _redis():
    import redis  # installed with openai-agents[redis]

    return redis.Redis.from_url(storage.REDIS_URL, decode_responses=True)


def _db() -> sqlite3.Connection:
    con = sqlite3.connect(storage.data_dir() / "leads.db")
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
    row = {"id": ref, "created_at": datetime.now(IST).isoformat(timespec="seconds"), "kind": kind,
           "session_id": session_id, **{c: fields.get(c) for c in COLS}}
    if storage.REDIS_URL:
        with _redis() as r:
            r.set(REDIS_HASH + ref, json.dumps(row))
            r.lpush(REDIS_LIST, ref)
    else:
        with _db() as con:
            con.execute(
                f"INSERT INTO leads ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})", list(row.values())
            )
    return ref


def update_email_status(ref: str, status: str) -> None:
    if storage.REDIS_URL:
        with _redis() as r:
            raw = r.get(REDIS_HASH + ref)
            if raw:
                row = json.loads(raw)
                row["email_status"] = status
                r.set(REDIS_HASH + ref, json.dumps(row))
    else:
        with _db() as con:
            con.execute("UPDATE leads SET email_status=? WHERE id=?", (status, ref))


def list_leads(limit: int = 200) -> list[dict]:
    if storage.REDIS_URL:
        with _redis() as r:
            refs = r.lrange(REDIS_LIST, 0, limit - 1)
            raws = r.mget([REDIS_HASH + x for x in refs]) if refs else []
            return [json.loads(x) for x in raws if x]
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


def _lead_lines(ref: str, lead: dict) -> str:
    return (
        f"Reference: {ref}\nName: {lead.get('name')}\nPhone: {lead.get('phone')}\n"
        f"Email: {lead.get('email') or '-'}\nCity: {lead.get('city') or '-'}\n"
        f"Employment: {lead.get('employment') or '-'}\nMonthly income: {lead.get('monthly_income') or '-'}\n"
        f"Card of interest: {lead.get('card') or '-'}\nNotes: {lead.get('notes') or '-'}\n"
    )


def _send_email(subject: str, body: str, ics: tuple[str, str] | None = None) -> str:
    """Send to SALES_TEAM_EMAIL. `ics` is (ref, start-iso) to attach a calendar invite. Returns a status string."""
    to_addr = os.getenv("SALES_TEAM_EMAIL", "raunak95@gmail.com")
    host, user, pwd = os.getenv("SMTP_HOST"), os.getenv("SMTP_USER"), os.getenv("SMTP_PASSWORD")
    if not (host and user and pwd):
        log.warning("SMTP not configured; '%s' saved but not emailed", subject)
        return "saved (SMTP not configured, not emailed)"
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = os.getenv("SMTP_FROM", user)
    msg["To"] = to_addr
    msg.set_content(body)
    if ics:
        ref, start_iso = ics
        cal = build_ics(ref, datetime.fromisoformat(start_iso), subject, body, msg["From"], to_addr)
        msg.add_attachment(cal.encode(), maintype="text", subtype="calendar", filename="callback.ics",
                           params={"method": "REQUEST"})
    try:
        port = int(os.getenv("SMTP_PORT", "587"))
        with smtplib.SMTP(host, port, timeout=20) as s:
            s.starttls()
            s.login(user, pwd)
            s.send_message(msg)
        return f"emailed to {to_addr}"
    except Exception as exc:  # never break the conversation because email failed
        log.exception("failed to send '%s'", subject)
        return f"saved (email failed: {type(exc).__name__})"


def send_callback_invite(ref: str, start: datetime, lead: dict) -> str:
    """Email a calendar invite for the callback to the sales specialist."""
    when = start.strftime("%A, %d %B %Y at %I:%M %p IST")
    subject = f"Credit card callback: {lead.get('name') or 'Customer'} ({lead.get('card') or 'card enquiry'})"
    body = f"A customer asked the HDFC Bank credit card voice agent for a callback.\n\nWhen: {when}\n" + _lead_lines(ref, lead)
    return _send_email(subject, body, ics=(ref, start.isoformat()))


def send_application_notice(ref: str, lead: dict) -> str:
    """Email a new application lead to the sales team so it is never lost."""
    subject = f"New credit card application: {lead.get('name') or 'Customer'} ({lead.get('card') or 'card'})"
    body = "A customer started an application with the HDFC Bank credit card voice agent.\n\n" + _lead_lines(ref, lead)
    return _send_email(subject, body)
