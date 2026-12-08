"""In-process sliding-window rate limits.

Guest sessions are free to create, so without a limit the guest quota is no limit at
all, and signed-in users had none. Counters live in memory: production runs one API
task, and AWS WAF limits per IP in front of the load balancer. With N tasks the
effective limit is N times higher, which is acceptable for cost protection.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque

from fastapi import Depends, HTTPException, Request

from app.auth import CurrentUser, current_user
from app.config import Settings, get_settings
from app.infrastructure.observability import count

_DAY = 86400.0


class SlidingWindowLimiter:
    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()
        self._calls = 0

    def hit(self, rules: list[tuple[str, int, float]], *, now: float | None = None) -> float | None:
        """Record one request against every (key, limit, window) rule.

        Returns None when allowed, else seconds until the tightest rule frees a slot.
        Nothing is recorded for a rejected request, so being limited does not extend it.
        """
        now = time.monotonic() if now is None else now
        with self._lock:
            retry = 0.0
            for key, limit, window in rules:
                hits = self._hits.setdefault(key, deque())
                while hits and hits[0] <= now - window:
                    hits.popleft()
                if limit >= 0 and len(hits) >= limit:
                    retry = max(retry, hits[0] + window - now) if hits else max(retry, window)
            if retry > 0:
                return retry
            for key, _limit, _window in rules:
                self._hits[key].append(now)
            self._calls += 1
            if self._calls % 1000 == 0:
                self._sweep(now)
            return None

    def _sweep(self, now: float) -> None:
        for key in [k for k, hits in self._hits.items() if not hits or hits[-1] <= now - _DAY]:
            del self._hits[key]

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


LIMITER = SlidingWindowLimiter()


def client_ip(request: Request, settings: Settings) -> str:
    if settings.trust_proxy_headers:
        forwarded = request.headers.get("x-forwarded-for", "")
        # The ALB appends the address it saw; anything before it is client-supplied.
        last = forwarded.split(",")[-1].strip()
        if last:
            return last
    return request.client.host if request.client else "unknown"


def _enforce(bucket: str, rules: list[tuple[str, int, float]]) -> None:
    retry = LIMITER.hit(rules)
    if retry is None:
        return
    count("RateLimited", dimensions={"Bucket": bucket})
    seconds = max(1, math.ceil(retry))
    raise HTTPException(
        status_code=429,
        detail=f"Too many requests. Try again in {seconds} seconds.",
        headers={"Retry-After": str(seconds)},
    )


def _user_and_ip_rules(
    bucket: str, user_id: str, ip: str, limits: list[tuple[int, float]], multiplier: int
) -> list[tuple[str, int, float]]:
    rules = []
    for limit, window in limits:
        rules.append((f"{bucket}:user:{user_id}:{int(window)}", limit, window))
        rules.append((f"{bucket}:ip:{ip}:{int(window)}", limit * max(1, multiplier), window))
    return rules


def limit_guest_sessions(request: Request, settings: Settings = Depends(get_settings)) -> None:
    if not settings.rate_limit_enabled:
        return
    ip = client_ip(request, settings)
    _enforce("guest_session", [
        (f"guest_session:ip:{ip}:hour", settings.rate_limit_guest_sessions_per_hour, 3600.0),
        (f"guest_session:ip:{ip}:day", settings.rate_limit_guest_sessions_per_day, _DAY),
    ])


def limit_ai(
    request: Request,
    user: CurrentUser = Depends(current_user),
    settings: Settings = Depends(get_settings),
) -> None:
    if not settings.rate_limit_enabled:
        return
    _enforce("ai", _user_and_ip_rules(
        "ai", user.user_id, client_ip(request, settings),
        [(settings.rate_limit_ai_per_minute, 60.0), (settings.rate_limit_ai_per_day, _DAY)],
        settings.rate_limit_ip_multiplier,
    ))


def limit_uploads(
    request: Request,
    user: CurrentUser = Depends(current_user),
    settings: Settings = Depends(get_settings),
) -> None:
    if not settings.rate_limit_enabled:
        return
    _enforce("upload", _user_and_ip_rules(
        "upload", user.user_id, client_ip(request, settings),
        [(settings.rate_limit_uploads_per_hour, 3600.0)],
        settings.rate_limit_ip_multiplier,
    ))
