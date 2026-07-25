"""
Telegram Notifier — Lite
=========================
pip install requests
Run standalone to test your bot before launching the detector.
"""

import requests
from datetime import datetime

TELEGRAM_BOT_TOKEN = "YOUR_TELEGRAM_BOT_TOKEN"  # ← Replace
TELEGRAM_CHAT_ID   = "YOUR_TELEGRAM_CHAT_ID"    # ← Replace

def send_text(msg: str):
    url  = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    r    = requests.post(url, data={"chat_id": TELEGRAM_CHAT_ID,
                                    "text": msg, "parse_mode": "HTML"}, timeout=10)
    return r.ok

def send_photo(path: str, caption: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto"
    with open(path, "rb") as f:
        r = requests.post(url,
                          data={"chat_id": TELEGRAM_CHAT_ID,
                                "caption": caption, "parse_mode": "HTML"},
                          files={"photo": f}, timeout=15)
    return r.ok

if __name__ == "__main__":
    ok = send_text(
        f"🔧 <b>Bot Test OK</b>\n"
        f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )
    print("✓ Telegram working!" if ok else "✗ Check your TOKEN and CHAT_ID")
