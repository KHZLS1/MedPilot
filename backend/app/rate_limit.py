"""轻量进程内滑动窗口频率限制器（保护高开销大模型/多模态接口）。

按登录用户 ID 分桶，防止单账号高频刷爆大模型额度。
可通过 `.env` 的 `API_RATE_LIMIT_PER_MIN` 调整（<=0 时关闭限流）。
"""
from __future__ import annotations

import threading
import time

from fastapi import Depends, HTTPException

from .auth import get_current_user
from .config import settings
from .models import User

_WINDOW_SEC = 60.0
_MAX_BUCKETS = 10_000


class SlidingWindowLimiter:
    def __init__(self, window_sec: float = _WINDOW_SEC):
        self._window = window_sec
        self._hits: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def _prune_locked(self, now: float) -> None:
        expired = [
            k for k, ts in self._hits.items()
            if not any(now - t < self._window for t in ts)
        ]
        for k in expired:
            self._hits.pop(k, None)
        while len(self._hits) >= _MAX_BUCKETS:
            self._hits.pop(next(iter(self._hits)), None)

    def allow(self, key: str, max_requests: int) -> tuple[bool, int]:
        """返回 `(是否放行, 建议重试秒数)`。"""
        if max_requests <= 0:
            return True, 0
        now = time.monotonic()
        with self._lock:
            if len(self._hits) >= _MAX_BUCKETS and key not in self._hits:
                self._prune_locked(now)
            recent = [t for t in self._hits.get(key, []) if now - t < self._window]
            if len(recent) >= max_requests:
                retry_after = max(1, int(self._window - (now - recent[0])) + 1)
                self._hits[key] = recent
                return False, retry_after
            recent.append(now)
            self._hits[key] = recent
            return True, 0

    def reset(self, key: str | None = None) -> None:
        with self._lock:
            if key is None:
                self._hits.clear()
            else:
                self._hits.pop(key, None)


llm_limiter = SlidingWindowLimiter(window_sec=_WINDOW_SEC)


def enforce_llm_rate_limit(user: User = Depends(get_current_user)) -> None:
    """FastAPI 依赖：对高开销 LLM/多模态接口按用户实施每分钟频率限制。"""
    limit = int(settings.api_rate_limit_per_min or 0)
    if limit <= 0:
        return
    ok, retry_after = llm_limiter.allow(f"u:{user.id}", limit)
    if not ok:
        raise HTTPException(
            status_code=429,
            detail=f"请求过于频繁，请 {retry_after} 秒后再试",
            headers={"Retry-After": str(retry_after)},
        )
