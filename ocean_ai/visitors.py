"""Session-based visits: atomic Redis INCR for cloud, JSON fallback for local demo.

No cookies, IP addresses, or other person-identifying attributes are stored.
Counts represent newly connected Streamlit sessions, NOT unique people.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import requests

LOCK = threading.RLock()
DEFAULT_KEY = "aryaa_ocean_environment_ai:visits_total"


class CounterError(RuntimeError):
    """Persistent counter could not be read/written."""


@dataclass(frozen=True)
class CounterStatus:
    total: int | None
    backend: str
    message: str


class LocalCounter:
    """Thread-safe file fallback, valid only while local filesystem persists."""
    mode = "local"

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def read(self) -> int:
        with LOCK:
            try:
                if not self.path.exists():
                    return 0
                obj = json.loads(self.path.read_text(encoding="utf-8"))
                count = obj["visits"]
                if not isinstance(count, int) or count < 0:
                    raise ValueError("Counter contains an invalid visit total.")
                return count
            except (ValueError, KeyError, OSError, TypeError) as e:
                raise CounterError(f"Unable to read the local counter: {e}") from e

    def increment(self) -> int:
        with LOCK:
            count = self.read() + 1
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=self.path.parent,
                    prefix="visits_", suffix=".tmp", delete=False,
                ) as temp:
                    json.dump({"visits": count}, temp)
                    temp.flush()
                    os.fsync(temp.fileno())
                    tmp_path = Path(temp.name)
                tmp_path.replace(self.path)
            except OSError as e:
                raise CounterError(f"Unable to update the local counter: {e}") from e
            return count


class UpstashCounter:
    """Server-side Upstash REST Redis, using atomic single-command INCR."""
    mode = "persistent"

    def __init__(self, url: str, token: str, key: str = DEFAULT_KEY):
        url = url.strip().rstrip("/")
        if not url.startswith("https://"):
            raise ValueError("UPSTASH_REDIS_REST_URL must use HTTPS.")
        if not token.strip():
            raise ValueError("Missing UPSTASH_REDIS_REST_TOKEN.")
        self.url, self.token, self.key = url, token, key

    def _execute(self, command: str) -> Any:
        try:
            response = requests.post(
                self.url,
                headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"},
                json=[command, self.key], timeout=(3.0, 6.0),
            )
            response.raise_for_status()
            payload = response.json()
            if "error" in payload or "result" not in payload:
                raise CounterError("Persistent counter returned an error.")
            return payload["result"]
        except (requests.RequestException, ValueError) as exc:
            # Avoid leaking service responses that might contain credentials.
            raise CounterError("Persistent counter service is unreachable or misconfigured.") from exc

    def read(self) -> int:
        result = self._execute("GET")
        if result is None:
            return 0
        try:
            value = int(result)
            if value < 0:
                raise ValueError("Negative count")
            return value
        except (TypeError, ValueError) as e:
            raise CounterError("Persistent counter response was invalid.") from e

    def increment(self) -> int:
        result = self._execute("INCR")
        try:
            value = int(result)
            if value <= 0:
                raise ValueError("Invalid visit total")
            return value
        except (TypeError, ValueError) as e:
            raise CounterError("Persistent increment returned an invalid count.") from e


def create_counter(
    settings: Mapping[str, str] | None = None,
    local_path: Path | None = None,
) -> LocalCounter | UpstashCounter:
    settings = settings or {}
    url = settings.get("UPSTASH_REDIS_REST_URL", "") or os.getenv("UPSTASH_REDIS_REST_URL", "")
    token = settings.get("UPSTASH_REDIS_REST_TOKEN", "") or os.getenv("UPSTASH_REDIS_REST_TOKEN", "")
    key = settings.get("VISITOR_COUNTER_KEY", "") or os.getenv("VISITOR_COUNTER_KEY", DEFAULT_KEY)
    if url and token:
        return UpstashCounter(str(url), str(token), str(key))
    if url or token:
        raise CounterError("Set BOTH Upstash URL and token in Streamlit Cloud secrets.")
    return LocalCounter(local_path or (Path(__file__).resolve().parent.parent / ".localdata" / "visits.json"))


def count_new_session(backend: LocalCounter | UpstashCounter, state: Any) -> CounterStatus:
    """Increment once per Streamlit session, not on each widget/page rerun."""
    if not state.get("_ocean_visitor_recorded", False):
        try:
            count = backend.increment()
            state["_ocean_visitor_recorded"] = True
            state["_ocean_last_visit_total"] = count
        except CounterError:
            return CounterStatus(None, backend.mode, "Could not record this visit. Please check counter configuration.")
    try:
        count = backend.read()
        state["_ocean_last_visit_total"] = count
        warning = (
            "Cloud-persistent count (counts sessions, not unique people)."
            if backend.mode == "persistent" else
            "Local demo count. Streamlit Community Cloud can erase local storage; configure Upstash to preserve totals."
        )
        return CounterStatus(count, backend.mode, warning)
    except CounterError:
        return CounterStatus(
            state.get("_ocean_last_visit_total"), backend.mode,
            "Counter service unavailable; displaying the last verified total, if any.",
        )
