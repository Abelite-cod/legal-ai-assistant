"""Process-local sliding-window limits for the current single-worker deployment."""
from collections import defaultdict, deque
from threading import Lock
from time import monotonic

_requests = defaultdict(deque)
_lock = Lock()


def enforce_rate_limit(key: str, limit: int, window_seconds: int) -> None:
    now = monotonic()
    with _lock:
        queue = _requests[key]
        while queue and now - queue[0] >= window_seconds:
            queue.popleft()
        if len(queue) >= limit:
            from fastapi import HTTPException
            raise HTTPException(429, "Request limit reached. Please try again later.", headers={"Retry-After": str(window_seconds)})
        queue.append(now)
        if len(_requests) > 10000:
            expired_keys = [k for k, events in _requests.items() if not events or now - events[-1] >= window_seconds]
            for expired in expired_keys:
                _requests.pop(expired, None)


def reset_rate_limits() -> None:
    """Clear in-memory buckets; exposed for isolated tests and process maintenance."""
    with _lock:
        _requests.clear()
