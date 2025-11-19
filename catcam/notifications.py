from __future__ import annotations

from pathlib import Path
from typing import Any

from . import config


class PushoverClient:
    """Thin wrapper around the Pushover API."""

    def __init__(
        self,
        *,
        enabled: bool | None = None,
        user_key: str | None = None,
        app_token: str | None = None,
    ) -> None:
        self.enabled = config.ENABLE_PUSH if enabled is None else enabled
        self.user_key = user_key or config.PO_USER
        self.app_token = app_token or config.PO_TOKEN

    def send(self, title: str, message: str, image_path: str | Path | None = None) -> bool:
        if not self.enabled or not self.user_key or not self.app_token:
            return False
        try:
            import requests
        except Exception:
            print("Pushover: requests not installed; skipping push.")
            return False

        url = "https://api.pushover.net/1/messages.json"
        data: dict[str, Any] = {
            "token": self.app_token,
            "user": self.user_key,
            "title": title,
            "message": message,
        }
        files = None
        try:
            if image_path:
                path = Path(image_path)
                if path.exists():
                    files = {"attachment": path.open("rb")}
            resp = requests.post(url, data=data, files=files, timeout=10)
            if resp.status_code != 200:
                print("Pushover error:", resp.status_code, resp.text[:200])
                return False
            return True
        except Exception as exc:
            print("Pushover exception:", exc)
            return False
        finally:
            if files and "attachment" in files:
                try:
                    files["attachment"].close()
                except Exception:
                    pass


__all__ = ["PushoverClient"]
