"""Send one sample callback invite to SALES_TEAM_EMAIL, to check the SMTP settings in .env.

    python scripts/test_invite.py

Uses a made-up caller and a slot tomorrow at 5 PM IST. Prints the delivery status. Nothing is saved as a lead.
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

from app import leads  # noqa: E402

start = (datetime.now(leads.IST) + timedelta(days=1)).replace(hour=17, minute=0, second=0, microsecond=0)
lead = {"name": "Test Caller", "phone": "9000000000", "card": "Millennia (test invite)"}
print(f"Sending a {leads.CALLBACK_MINUTES}-minute invite for {start:%a %d %b, %I:%M %p IST} to {leads.recipient()}...")
print(leads.send_callback_invite("CB-TEST0001", start, lead))
