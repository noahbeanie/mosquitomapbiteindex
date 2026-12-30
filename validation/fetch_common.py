"""Shared download helpers for validation fetchers.

Caches go under validation/cache/, which is git-ignored. Requests carry a
research User-Agent and pause between calls so public services are not hammered.
"""
from __future__ import annotations

import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
USER_AGENT = "mosquitomap-validation/1.0 (research; https://github.com/noahbeanie/mosquitomapbiteindex)"


def download(url: str, dest: Path, pause_s: float = 0.4, timeout: float = 120.0,
             retries: int = 5, force: bool = False) -> Path:
    """Fetch ``url`` to ``dest`` unless the file is already cached."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    last: Optional[Exception] = None
    delay = 2.0
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = response.read()
            dest.write_bytes(data)
            time.sleep(pause_s)
            return dest
        except (urllib.error.URLError, TimeoutError, ConnectionError) as err:
            last = err
            time.sleep(delay)
            delay = min(delay * 1.5, 20.0)
    raise RuntimeError(f"download failed for {url}: {last}")


def get_bytes(url: str, timeout: float = 60.0, retries: int = 4) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    last: Optional[Exception] = None
    delay = 2.0
    for _ in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as err:
            if err.code in (401, 403, 404):
                raise
            last = err
        except (urllib.error.URLError, TimeoutError, ConnectionError) as err:
            last = err
        time.sleep(delay)
        delay = min(delay * 1.5, 16.0)
    raise RuntimeError(f"GET failed for {url}: {last}")
