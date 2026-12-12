"""Generate ClearML's local HOCON configuration (JSON is a HOCON subset)."""
import json
import os
from pathlib import Path
from secrets import token_hex

os.umask(0o077)
config = Path(__file__).parent / "private"
config.mkdir(mode=0o700)  # Refuse to overwrite existing credentials.
user = {"username": "tim", "name": "Tim", "password": token_hex(16)}
auth = {"fixed_users": {"enabled": True, "pass_hashed": False, "users": [user]}}
secure = {
    "http": {"session_secret": {"apiserver": token_hex(32)}},
    "auth": {"token_secret": token_hex(32)},
    "credentials": {
        service: {"user_key": token_hex(10), "user_secret": token_hex(20)}
        for service in ("apiserver", "fileserver", "webserver", "services_agent", "tests")
    },
}
for name, data in [("apiserver", {"auth": auth}), ("secure", secure)]:
    (config / f"{name}.conf").write_text(json.dumps(data, indent=2) + "\n")
