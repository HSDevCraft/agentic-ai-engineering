"""
Module 5.4: Rate Limiting & Quota Management
=============================================

Production rate-limiting strategies for AI agents:
1. Token Bucket (smooth bursts)
2. Sliding Window (strict per-window)
3. Fixed Window (simple, cheap)
4. Per-user / per-tier quotas
5. Cost-based budgeting
6. Adaptive throttling
"""

import time
import threading
from collections import deque, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Dict, List, Optional
from functools import wraps


# =============================================================================
# 1. Base Rate Limiter Interface
# =============================================================================

class RateLimitExceeded(Exception):
    """Raised when a rate limit is hit."""
    def __init__(self, limiter: str, retry_after: float = 0):
        self.limiter = limiter
        self.retry_after = retry_after
        super().__init__(f"Rate limit exceeded for '{limiter}'. Retry after {retry_after:.1f}s")


@dataclass
class RateLimitResult:
    allowed: bool
    remaining: int
    reset_in_seconds: float
    retry_after: float = 0.0
    reason: Optional[str] = None


# =============================================================================
# 2. Token Bucket — smooth burst handling
# =============================================================================

class TokenBucketLimiter:
    """
    Token Bucket algorithm:
    - Tokens refill at a constant rate
    - Burst capacity = bucket size
    - Best for: API calls, smooth traffic shaping

    Example: 60 req/min with burst of 10 → allows 10 quick requests
    """

    def __init__(self, rate_per_second: float, burst: int = None):
        self.rate = rate_per_second
        self.burst = burst or max(1, int(rate_per_second * 2))
        self._tokens = float(self.burst)
        self._last_refill = time.monotonic()
        self._lock = threading.Lock()

    def _refill(self):
        now = time.monotonic()
        elapsed = now - self._last_refill
        self._tokens = min(self.burst, self._tokens + elapsed * self.rate)
        self._last_refill = now

    def check(self, tokens: int = 1) -> RateLimitResult:
        with self._lock:
            self._refill()
            if self._tokens >= tokens:
                self._tokens -= tokens
                return RateLimitResult(
                    allowed=True,
                    remaining=int(self._tokens),
                    reset_in_seconds=0,
                )
            wait = (tokens - self._tokens) / self.rate
            return RateLimitResult(
                allowed=False,
                remaining=0,
                reset_in_seconds=wait,
                retry_after=wait,
                reason="token_bucket_empty",
            )

    def consume(self, tokens: int = 1, block: bool = False) -> bool:
        """Consume tokens; optionally block until available."""
        result = self.check(tokens)
        if result.allowed:
            return True
        if block:
            time.sleep(result.retry_after)
            return self.consume(tokens, block=False)
        raise RateLimitExceeded("token_bucket", result.retry_after)


# =============================================================================
# 3. Sliding Window — strict request counting
# =============================================================================

class SlidingWindowLimiter:
    """
    Sliding Window algorithm:
    - Counts requests in a rolling time window
    - No burst allowance beyond limit
    - Best for: strict per-user quotas

    Example: max 100 requests per 60s window, checked every second
    """

    def __init__(self, max_requests: int, window_seconds: float):
        self.max_requests = max_requests
        self.window = window_seconds
        self._timestamps: deque = deque()
        self._lock = threading.Lock()

    def check(self) -> RateLimitResult:
        now = time.monotonic()
        cutoff = now - self.window

        with self._lock:
            # Remove expired entries
            while self._timestamps and self._timestamps[0] < cutoff:
                self._timestamps.popleft()

            count = len(self._timestamps)
            remaining = max(0, self.max_requests - count)

            if count < self.max_requests:
                self._timestamps.append(now)
                reset_in = (self._timestamps[0] + self.window - now) if self._timestamps else 0
                return RateLimitResult(allowed=True, remaining=remaining - 1, reset_in_seconds=reset_in)

            # Limit exceeded — when will oldest request expire?
            retry_after = self._timestamps[0] + self.window - now
            return RateLimitResult(
                allowed=False,
                remaining=0,
                reset_in_seconds=retry_after,
                retry_after=retry_after,
                reason="sliding_window_full",
            )

    def consume(self) -> None:
        result = self.check()
        if not result.allowed:
            raise RateLimitExceeded("sliding_window", result.retry_after)


# =============================================================================
# 4. Fixed Window — cheap, simple
# =============================================================================

class FixedWindowLimiter:
    """
    Fixed Window algorithm:
    - Counter resets at fixed intervals
    - Simplest implementation, cheapest to store in Redis
    - Weakness: allows 2x burst at window boundary

    Best for: daily/hourly quotas, billing periods
    """

    def __init__(self, max_requests: int, window_seconds: float):
        self.max_requests = max_requests
        self.window = window_seconds
        self._count = 0
        self._window_start = time.monotonic()
        self._lock = threading.Lock()

    def check(self) -> RateLimitResult:
        now = time.monotonic()
        with self._lock:
            if now - self._window_start >= self.window:
                self._count = 0
                self._window_start = now

            remaining = max(0, self.max_requests - self._count)
            reset_in = self._window_start + self.window - now

            if self._count < self.max_requests:
                self._count += 1
                return RateLimitResult(allowed=True, remaining=remaining - 1, reset_in_seconds=reset_in)

            return RateLimitResult(
                allowed=False, remaining=0,
                reset_in_seconds=reset_in, retry_after=reset_in,
                reason="fixed_window_exceeded",
            )

    def consume(self) -> None:
        result = self.check()
        if not result.allowed:
            raise RateLimitExceeded("fixed_window", result.retry_after)


# =============================================================================
# 5. Per-User / Per-Tier Quota Manager
# =============================================================================

class Tier(Enum):
    FREE       = "free"
    BASIC      = "basic"
    PRO        = "pro"
    ENTERPRISE = "enterprise"


@dataclass
class TierConfig:
    tier: Tier
    requests_per_minute: int
    requests_per_day: int
    tokens_per_day: int
    max_concurrent: int
    burst_multiplier: float = 1.5


TIER_CONFIGS: Dict[Tier, TierConfig] = {
    Tier.FREE:       TierConfig(Tier.FREE,        10,   100,    50_000,   1),
    Tier.BASIC:      TierConfig(Tier.BASIC,        60,  1_000,  500_000,  3),
    Tier.PRO:        TierConfig(Tier.PRO,         300,  10_000, 5_000_000, 10),
    Tier.ENTERPRISE: TierConfig(Tier.ENTERPRISE, 1000, 100_000, 50_000_000, 50),
}


@dataclass
class UserQuota:
    user_id: str
    tier: Tier
    daily_requests: int = 0
    daily_tokens: int = 0
    last_reset: datetime = field(default_factory=datetime.now)
    _minute_limiter: Any = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        cfg = TIER_CONFIGS[self.tier]
        self._minute_limiter = TokenBucketLimiter(
            rate_per_second=cfg.requests_per_minute / 60,
            burst=int(cfg.requests_per_minute * cfg.burst_multiplier)
        )


class QuotaManager:
    """
    Manages per-user, per-tier quotas.

    Tracks:
    - Per-minute rate (token bucket per user)
    - Daily request count
    - Daily token budget
    - Concurrent request limit
    """

    def __init__(self):
        self._users: Dict[str, UserQuota] = {}
        self._concurrent: Dict[str, int] = defaultdict(int)
        self._lock = threading.Lock()

    def register_user(self, user_id: str, tier: Tier = Tier.FREE) -> UserQuota:
        with self._lock:
            if user_id not in self._users:
                self._users[user_id] = UserQuota(user_id=user_id, tier=tier)
            return self._users[user_id]

    def _reset_daily_if_needed(self, quota: UserQuota):
        if (datetime.now() - quota.last_reset).total_seconds() >= 86400:
            quota.daily_requests = 0
            quota.daily_tokens = 0
            quota.last_reset = datetime.now()

    def check_and_consume(self, user_id: str, tokens: int = 0) -> RateLimitResult:
        with self._lock:
            quota = self._users.get(user_id)
            if not quota:
                return RateLimitResult(allowed=False, remaining=0, reset_in_seconds=0,
                                       reason="user_not_registered")

            cfg = TIER_CONFIGS[quota.tier]
            self._reset_daily_if_needed(quota)

            # Check daily request limit
            if quota.daily_requests >= cfg.requests_per_day:
                reset_in = 86400 - (datetime.now() - quota.last_reset).total_seconds()
                return RateLimitResult(allowed=False, remaining=0, reset_in_seconds=reset_in,
                                       retry_after=reset_in, reason="daily_request_limit")

            # Check daily token budget
            if tokens and quota.daily_tokens + tokens > cfg.tokens_per_day:
                return RateLimitResult(allowed=False, remaining=0, reset_in_seconds=86400,
                                       reason="daily_token_budget")

            # Check concurrent limit
            if self._concurrent[user_id] >= cfg.max_concurrent:
                return RateLimitResult(allowed=False, remaining=0, reset_in_seconds=5,
                                       retry_after=5, reason="max_concurrent_exceeded")

        # Check per-minute rate (outside global lock)
        result = quota._minute_limiter.check()
        if not result.allowed:
            return result

        # All checks passed — consume
        with self._lock:
            quota.daily_requests += 1
            quota.daily_tokens += tokens
            self._concurrent[user_id] += 1

        result.remaining = cfg.requests_per_day - quota.daily_requests
        return result

    def release(self, user_id: str):
        """Call when request completes to decrement concurrent count."""
        with self._lock:
            if self._concurrent[user_id] > 0:
                self._concurrent[user_id] -= 1

    def get_usage(self, user_id: str) -> Optional[Dict]:
        quota = self._users.get(user_id)
        if not quota:
            return None
        cfg = TIER_CONFIGS[quota.tier]
        self._reset_daily_if_needed(quota)
        return {
            "user_id": user_id,
            "tier": quota.tier.value,
            "daily_requests": {"used": quota.daily_requests, "limit": cfg.requests_per_day},
            "daily_tokens":   {"used": quota.daily_tokens,   "limit": cfg.tokens_per_day},
            "concurrent":     {"active": self._concurrent[user_id], "limit": cfg.max_concurrent},
        }


# =============================================================================
# 6. Cost-Based Budget Limiter
# =============================================================================

MODEL_COSTS_PER_1K = {
    "gpt-4o":            {"input": 0.005,   "output": 0.015},
    "gpt-4-turbo":       {"input": 0.01,    "output": 0.03},
    "gpt-4o-mini":       {"input": 0.00015, "output": 0.0006},
    "claude-3-opus":     {"input": 0.015,   "output": 0.075},
    "claude-3-haiku":    {"input": 0.00025, "output": 0.00125},
    "llama3.1:8b":       {"input": 0.0,     "output": 0.0},      # local = free
    "mistral:7b":        {"input": 0.0,     "output": 0.0},
}


class CostBudgetLimiter:
    """
    Tracks cost and enforces a budget cap.
    Supports daily / monthly budget windows.
    """

    def __init__(self, daily_budget_usd: float, monthly_budget_usd: float = None):
        self.daily_budget = daily_budget_usd
        self.monthly_budget = monthly_budget_usd or daily_budget_usd * 30
        self._daily_cost = 0.0
        self._monthly_cost = 0.0
        self._day_start = datetime.now().replace(hour=0, minute=0, second=0)
        self._month_start = datetime.now().replace(day=1, hour=0, minute=0, second=0)
        self._lock = threading.Lock()

    def _reset_windows(self):
        now = datetime.now()
        if now >= self._day_start + timedelta(days=1):
            self._daily_cost = 0.0
            self._day_start = now.replace(hour=0, minute=0, second=0)
        if now >= self._month_start + timedelta(days=30):
            self._monthly_cost = 0.0
            self._month_start = now.replace(day=1, hour=0, minute=0, second=0)

    @staticmethod
    def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
        costs = MODEL_COSTS_PER_1K.get(model, {"input": 0.001, "output": 0.002})
        return (input_tokens / 1000) * costs["input"] + (output_tokens / 1000) * costs["output"]

    def check_and_record(self, model: str, input_tokens: int, output_tokens: int) -> RateLimitResult:
        cost = self.estimate_cost(model, input_tokens, output_tokens)

        with self._lock:
            self._reset_windows()

            if self._daily_cost + cost > self.daily_budget:
                reset_in = (self._day_start + timedelta(days=1) - datetime.now()).total_seconds()
                return RateLimitResult(allowed=False, remaining=0, reset_in_seconds=reset_in,
                                       reason=f"daily_budget_exceeded (${self._daily_cost:.4f}/${self.daily_budget})")

            if self._monthly_cost + cost > self.monthly_budget:
                return RateLimitResult(allowed=False, remaining=0, reset_in_seconds=86400 * 7,
                                       reason="monthly_budget_exceeded")

            self._daily_cost += cost
            self._monthly_cost += cost

        return RateLimitResult(
            allowed=True,
            remaining=int((self.daily_budget - self._daily_cost) / max(cost, 0.0001)),
            reset_in_seconds=0,
        )

    def get_spend(self) -> Dict:
        return {
            "daily":   {"spent": round(self._daily_cost, 4),   "budget": self.daily_budget},
            "monthly": {"spent": round(self._monthly_cost, 4), "budget": self.monthly_budget},
        }


# =============================================================================
# 7. Decorator Utilities
# =============================================================================

def rate_limited(limiter, cost_tokens: int = 1):
    """Decorator to wrap any function with rate limiting."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            if isinstance(limiter, TokenBucketLimiter):
                limiter.consume(cost_tokens, block=True)
            elif isinstance(limiter, SlidingWindowLimiter):
                limiter.consume()
            elif isinstance(limiter, FixedWindowLimiter):
                limiter.consume()
            return func(*args, **kwargs)
        return wrapper
    return decorator


# =============================================================================
# 8. Demo
# =============================================================================

def main():
    print("=" * 60)
    print("RATE LIMITING & QUOTA MANAGEMENT")
    print("=" * 60)

    # --- Token Bucket ---
    print("\n📌 TOKEN BUCKET (10 req/s, burst=5)")
    bucket = TokenBucketLimiter(rate_per_second=10, burst=5)
    for i in range(7):
        r = bucket.check()
        status = "✅" if r.allowed else f"❌ wait {r.retry_after:.2f}s"
        print(f"  req {i+1}: {status} | remaining={r.remaining}")

    # --- Sliding Window ---
    print("\n📌 SLIDING WINDOW (5 req / 2s)")
    sw = SlidingWindowLimiter(max_requests=5, window_seconds=2)
    for i in range(7):
        r = sw.check()
        status = "✅" if r.allowed else f"❌ retry in {r.retry_after:.2f}s"
        print(f"  req {i+1}: {status}")

    # --- Quota Manager ---
    print("\n📌 PER-USER QUOTA MANAGER")
    qm = QuotaManager()
    qm.register_user("alice", Tier.FREE)
    qm.register_user("bob",   Tier.PRO)

    r = qm.check_and_consume("alice", tokens=500)
    print(f"  alice: allowed={r.allowed}, reason={r.reason}")
    qm.release("alice")

    r = qm.check_and_consume("bob", tokens=10_000)
    print(f"  bob:   allowed={r.allowed}")
    qm.release("bob")

    print("\n  Usage:")
    for uid in ("alice", "bob"):
        print(f"    {uid}: {qm.get_usage(uid)}")

    # --- Cost Budget ---
    print("\n📌 COST BUDGET LIMITER ($0.05/day)")
    budget = CostBudgetLimiter(daily_budget_usd=0.05)

    calls = [
        ("gpt-4o-mini", 500,  200),
        ("gpt-4o-mini", 500,  200),
        ("gpt-4-turbo", 2000, 800),   # expensive — may exceed budget
    ]
    for model, inp, out in calls:
        cost = CostBudgetLimiter.estimate_cost(model, inp, out)
        r = budget.check_and_record(model, inp, out)
        print(f"  {model} (${cost:.5f}): {'✅' if r.allowed else '❌'} {r.reason or ''}")

    print(f"\n  Spend: {budget.get_spend()}")

    # --- Decorator ---
    print("\n📌 RATE-LIMITED DECORATOR")
    api_limiter = TokenBucketLimiter(rate_per_second=2, burst=3)

    @rate_limited(api_limiter)
    def call_api(query: str) -> str:
        return f"Response to: {query}"

    for i in range(4):
        try:
            result = call_api(f"query_{i}")
            print(f"  ✅ {result}")
        except RateLimitExceeded as e:
            print(f"  ❌ {e}")


if __name__ == "__main__":
    main()
