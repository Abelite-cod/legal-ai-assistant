"""Process-local sliding-window limits for the current single-worker deployment."""
from collections import defaultdict, deque
from threading import Lock
from time import monotonic

_requests = defaultdict(deque)
_lock = Lock()
MAX_RATE_LIMIT_BUCKETS = 10000
MAX_RATE_LIMIT_WINDOW_SECONDS = 60 * 60


def enforce_rate_limit(key: str, limit: int, window_seconds: int) -> None:
    now = monotonic()
    with _lock:
        if key not in _requests and len(_requests) >= MAX_RATE_LIMIT_BUCKETS:
            # Drop buckets that cannot contain a live event for any configured
            # limit. If all buckets are still active, fail closed instead of
            # letting attacker-controlled keys grow memory without bound.
            expired_keys = [
                existing_key for existing_key, events in _requests.items()
                if not events or now - events[-1] >= MAX_RATE_LIMIT_WINDOW_SECONDS
            ]
            for expired in expired_keys:
                _requests.pop(expired, None)
            if len(_requests) >= MAX_RATE_LIMIT_BUCKETS:
                from fastapi import HTTPException
                raise HTTPException(429, "Request capacity is temporarily full. Please try again later.", headers={"Retry-After": str(MAX_RATE_LIMIT_WINDOW_SECONDS)})
        queue = _requests[key]
        while queue and now - queue[0] >= window_seconds:
            queue.popleft()
        if len(queue) >= limit:
            from fastapi import HTTPException
            raise HTTPException(429, "Request limit reached. Please try again later.", headers={"Retry-After": str(window_seconds)})
        queue.append(now)


def reset_rate_limits() -> None:
    """Clear in-memory buckets; exposed for isolated tests and process maintenance."""
    with _lock:
        _requests.clear()
