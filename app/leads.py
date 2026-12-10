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


CALLBACK_MINUTES = int(os.getenv("CALLBACK_MINUTES", "15"))   # length of the specialist's calendar slot


def _ics_text(v: str) -> str:
    return (v or "").replace("\\", "\\\\").replace("\n", "\\n").replace(",", "\\,").replace(";", "\\;")


def format_phone(digits: str) -> str:
    d = "".join(ch for ch in (digits or "") if ch.isdigit())[-10:]
    return f"+91 {d[:5]} {d[5:]}" if len(d) == 10 else (digits or "-")


def build_ics(ref: str, start: datetime, summary: str, description: str, organizer: str, attendee: str,
              location: str = "", minutes: int = CALLBACK_MINUTES) -> str:
    """A calendar invite (iCalendar REQUEST) for one callback slot, with a reminder 10 minutes before."""
    end = start + timedelta(minutes=minutes)
    fmt = lambda d: d.astimezone(ZoneInfo("UTC")).strftime("%Y%m%dT%H%M%SZ")  # noqa: E731
    lines = [
        "BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//HDFC Card Sales Voice Agent//EN", "CALSCALE:GREGORIAN",
        "METHOD:REQUEST",
        "BEGIN:VEVENT",
        f"UID:{ref}@hdfc-card-agent",
        f"DTSTAMP:{fmt(datetime.now(IST))}",
        f"DTSTART:{fmt(start)}",
        f"DTEND:{fmt(end)}",
        f"SUMMARY:{_ics_text(summary)}",
        f"LOCATION:{_ics_text(location)}",
        f"DESCRIPTION:{_ics_text(description)}",
        f"ORGANIZER;CN=HDFC Card Voice Agent:mailto:{organizer}",
        f"ATTENDEE;CN=Card Specialist;ROLE=REQ-PARTICIPANT;PARTSTAT=NEEDS-ACTION;RSVP=TRUE:mailto:{attendee}",
        "SEQUENCE:0", "STATUS:CONFIRMED", "TRANSP:OPAQUE",
        "BEGIN:VALARM", "ACTION:DISPLAY", f"DESCRIPTION:{_ics_text(summary)}", "TRIGGER:-PT10M", "END:VALARM",
        "END:VEVENT", "END:VCALENDAR", "",
    ]
    return "\r\n".join(_fold(line) for line in lines)


def _fold(line: str) -> str:
    """RFC 5545: lines longer than 75 octets continue on the next line after CRLF + space."""
    out, cur = [], b""
    for ch in line:
        b = ch.encode()
        if len(cur) + len(b) > (75 if not out else 74):
            out.append(cur.decode())
            cur = b""
        cur += b
    out.append(cur.decode())
    return "\r\n ".join(out)


def _lead_lines(ref: str, lead: dict) -> str:
    return (
        f"Name: {lead.get('name') or '-'}\nMobile: {format_phone(lead.get('phone'))}\n"
        f"Email: {lead.get('email') or '-'}\nCity: {lead.get('city') or '-'}\n"
        f"Employment: {lead.get('employment') or '-'}\nMonthly income: {lead.get('monthly_income') or '-'}\n"
        f"Card of interest: {lead.get('card') or '-'}\nNotes: {lead.get('notes') or '-'}\nReference: {ref}\n"
    )


def recipient() -> str:
    return os.getenv("SALES_TEAM_EMAIL", "raunak95@gmail.com")


def build_message(subject: str, body: str, ics: dict | None = None) -> EmailMessage:
    """Plain-text email; with `ics` (ref, start, location) it also carries the invite, both as a text/calendar
    alternative (so Gmail and Outlook show it as an event with Yes/No buttons) and as an .ics attachment."""
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = os.getenv("SMTP_FROM") or os.getenv("SMTP_USER") or "voice-agent@localhost"
    msg["To"] = recipient()
    msg.set_content(body)
    if ics:
        cal = build_ics(ics["ref"], ics["start"], subject, body, msg["From"], recipient(), ics.get("location", ""))
        msg.add_alternative(cal, subtype="calendar", params={"method": "REQUEST"})
        msg.add_attachment(cal.encode(), maintype="application", subtype="ics", filename="invite.ics")
    return msg


def _send_email(subject: str, body: str, ics: dict | None = None) -> str:
    """Send to SALES_TEAM_EMAIL over SMTP. Returns a status string (stored with the lead)."""
    host, user, pwd = os.getenv("SMTP_HOST"), os.getenv("SMTP_USER"), os.getenv("SMTP_PASSWORD")
    if not (host and user and pwd):
        missing = ", ".join(k for k, v in (("SMTP_HOST", host), ("SMTP_USER", user), ("SMTP_PASSWORD", pwd)) if not v)
        log.warning("email not sent ('%s'): %s not set", subject, missing)
        return f"saved, not emailed ({missing} not set)"
    msg = build_message(subject, body, ics)
    try:
        port = int(os.getenv("SMTP_PORT", "587"))
        if port == 465:
            with smtplib.SMTP_SSL(host, port, timeout=20) as s:
                s.login(user, pwd)
                s.send_message(msg)
        else:
            with smtplib.SMTP(host, port, timeout=20) as s:
                s.starttls()
                s.login(user, pwd)
                s.send_message(msg)
        log.info("emailed '%s' to %s", subject, msg["To"])
        return f"emailed to {msg['To']}"
    except Exception as exc:  # never break the conversation because email failed
        log.exception("failed to send '%s'", subject)
        return f"saved, email failed ({type(exc).__name__}: {str(exc)[:120]})"


def send_callback_invite(ref: str, start: datetime, lead: dict) -> str:
    """Email the sales specialist a CALLBACK_MINUTES-minute calendar invite with the caller's name and contact details."""
    when = start.strftime("%A, %d %B %Y, %I:%M %p IST")
    phone = format_phone(lead.get("phone"))
    subject = f"Callback: {lead.get('name') or 'Customer'}, {phone} ({lead.get('card') or 'card enquiry'})"
    body = (f"Call {lead.get('name') or 'the customer'} on {phone} at {when} ({CALLBACK_MINUTES} minutes).\n"
            f"They asked the HDFC Bank credit card voice agent for a specialist callback.\n\n" + _lead_lines(ref, lead))
    return _send_email(subject, body, ics={"ref": ref, "start": start, "location": f"Phone call: {phone}"})


def send_application_notice(ref: str, lead: dict) -> str:
    """Email a new application lead to the sales team so it is never lost."""
    subject = f"New credit card application: {lead.get('name') or 'Customer'}, {format_phone(lead.get('phone'))} ({lead.get('card') or 'card'})"
    body = "A customer started an application with the HDFC Bank credit card voice agent.\n\n" + _lead_lines(ref, lead)
    return _send_email(subject, body)


_pending: set = set()


def email_in_background(ref: str, send, *args) -> str:
    """Send without blocking the call (SMTP takes 1-3 s and the tools run on the event loop); the result is saved
    on the lead as email_status. Falls back to sending inline when there is no running loop."""
    import asyncio

    async def run():
        status = await asyncio.to_thread(send, ref, *args)
        await asyncio.to_thread(update_email_status, ref, status)

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        status = send(ref, *args)
        update_email_status(ref, status)
        return status
    task = loop.create_task(run())
    _pending.add(task)
    task.add_done_callback(_pending.discard)
    update_email_status(ref, "sending")
    return f"sending to {recipient()}"
