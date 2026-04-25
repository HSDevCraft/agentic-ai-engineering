# Rate Limiting & Quota Management

## Why Rate Limiting is Critical for AI Systems

LLM API costs are variable and unbounded. Without rate limiting:
- A bug can generate millions of API calls
- A single bad actor can exhaust your API budget
- Traffic spikes cause rate limit errors from the LLM provider

Rate limiting at your application level prevents all three.

```
WITHOUT RATE LIMITING:
  Bug in code → 10,000 requests in 60 seconds → $500 API bill in 1 minute

WITH RATE LIMITING:
  Bug in code → hits per-user rate limit → returns 429 to caller
  Max damage: budget_per_user × time_before_detection
```

---

## 1. Rate Limiting Algorithms

### 1.1 Token Bucket

The most flexible algorithm. Each user has a "bucket" of tokens. Requests consume tokens; the bucket refills at a fixed rate.

```
Bucket capacity: 100 tokens
Refill rate: 10 tokens/second

Second 0: Bucket = 100 tokens
  Request (10 tokens) → Bucket = 90 tokens  ✓ allowed
  Request (10 tokens) → Bucket = 80 tokens  ✓ allowed
  ...
  10 requests → Bucket = 0 tokens
  11th request → Bucket = 0 tokens          ✗ rejected

Second 1: Bucket refills to 10 tokens
  1 request → Bucket = 0 tokens             ✓ allowed
```

**Why it's good:** Allows bursting (multiple requests immediately after a quiet period) while enforcing long-term averages.

```python
import time
import threading

class TokenBucket:
    def __init__(self, capacity: float, refill_rate: float):
        """
        Args:
            capacity: Maximum tokens (burst limit)
            refill_rate: Tokens added per second
        """
        self.capacity = capacity
        self.refill_rate = refill_rate
        self.tokens = capacity
        self.last_refill = time.monotonic()
        self._lock = threading.Lock()
    
    def consume(self, tokens: float = 1.0) -> bool:
        """Try to consume tokens. Returns True if allowed, False if rate limited."""
        with self._lock:
            self._refill()
            
            if self.tokens >= tokens:
                self.tokens -= tokens
                return True
            return False
    
    def _refill(self):
        now = time.monotonic()
        elapsed = now - self.last_refill
        added = elapsed * self.refill_rate
        self.tokens = min(self.capacity, self.tokens + added)
        self.last_refill = now
    
    def time_until_available(self, tokens: float = 1.0) -> float:
        """How many seconds until we can consume `tokens`."""
        with self._lock:
            self._refill()
            deficit = tokens - self.tokens
            if deficit <= 0:
                return 0.0
            return deficit / self.refill_rate
```

### 1.2 Sliding Window Counter

Count requests in a rolling window. More accurate than fixed windows at window boundaries.

```
Sliding window: 60 seconds, limit: 100 requests

Time 59s: 90 requests in last 60s → 10 remaining
Time 60s: 91 requests in last 60s → 9 remaining
Time 61s: 85 requests in last 60s (10 from second 0 fell out) → 15 remaining
```

```python
import time
from collections import deque

class SlidingWindowCounter:
    def __init__(self, limit: int, window_seconds: float):
        self.limit = limit
        self.window = window_seconds
        self.requests = deque()  # timestamps of recent requests
        self._lock = threading.Lock()
    
    def is_allowed(self) -> bool:
        now = time.monotonic()
        cutoff = now - self.window
        
        with self._lock:
            # Remove old requests outside window
            while self.requests and self.requests[0] < cutoff:
                self.requests.popleft()
            
            if len(self.requests) < self.limit:
                self.requests.append(now)
                return True
            return False
    
    def current_count(self) -> int:
        now = time.monotonic()
        cutoff = now - self.window
        with self._lock:
            while self.requests and self.requests[0] < cutoff:
                self.requests.popleft()
            return len(self.requests)
```

### 1.3 Fixed Window Counter

Simplest approach. Count in fixed time windows (e.g., per minute, per hour).

```
Window: 60 seconds
Counter resets at: :00, :01, :02, ... (each minute)

08:00:00 - 08:00:59: 100 requests → limit reached
08:01:00: counter resets → 100 more requests allowed
```

**Known weakness:** "double burst" at window boundaries (100 requests at 08:00:59 + 100 at 08:01:00 = 200 in 2 seconds despite "100/min" limit). Use sliding window to avoid this.

---

## 2. Token-Based Rate Limiting

LLM APIs charge by tokens, not requests. Rate-limit by tokens for more accurate cost control.

```python
class TokenRateLimiter:
    """
    Rate limit based on tokens consumed (more accurate for LLM cost control).
    
    Instead of "100 requests/min", enforce "50,000 tokens/min".
    A 5,000-token request should count 5× as much as a 1,000-token request.
    """
    
    def __init__(self, max_tokens_per_minute: int, max_tokens_per_day: int):
        self.minute_bucket = TokenBucket(
            capacity=max_tokens_per_minute,
            refill_rate=max_tokens_per_minute / 60
        )
        self.day_bucket = TokenBucket(
            capacity=max_tokens_per_day,
            refill_rate=max_tokens_per_day / 86400  # per second
        )
    
    def allow_request(self, estimated_tokens: int) -> dict:
        """
        Check if a request with estimated_tokens should be allowed.
        Returns: {allowed: bool, retry_after_seconds: float}
        """
        # Check both limits
        minute_wait = self.minute_bucket.time_until_available(estimated_tokens)
        day_wait = self.day_bucket.time_until_available(estimated_tokens)
        
        wait = max(minute_wait, day_wait)
        
        if wait > 0:
            return {"allowed": False, "retry_after_seconds": wait}
        
        # Consume from both buckets
        self.minute_bucket.consume(estimated_tokens)
        self.day_bucket.consume(estimated_tokens)
        
        return {"allowed": True, "retry_after_seconds": 0}
```

---

## 3. Per-User Quota System

Different users get different limits based on their plan tier.

```
Plan: FREE
  daily_requests: 50
  daily_tokens: 100,000
  max_context_tokens: 8,000
  max_requests_per_minute: 5
  features: ["basic_chat", "rag"]

Plan: PRO ($20/month)
  daily_requests: 500
  daily_tokens: 1,000,000
  max_context_tokens: 32,000
  max_requests_per_minute: 30
  features: ["basic_chat", "rag", "agent", "code_execution"]

Plan: ENTERPRISE
  daily_requests: unlimited
  daily_tokens: 50,000,000
  max_context_tokens: 128,000
  max_requests_per_minute: 200
  features: ["all"]
  custom_model_access: True
```

```python
@dataclass
class UserQuota:
    user_id: str
    plan: str
    daily_request_limit: int
    daily_token_limit: int
    requests_per_minute: int
    max_context_tokens: int
    daily_spend_limit_usd: float

class QuotaManager:
    def __init__(self, redis_client, db):
        self.redis = redis_client
        self.db = db
        self.limiters = {}  # user_id → RateLimiter
    
    def check_quota(self, user_id: str, estimated_tokens: int) -> dict:
        quota = self.get_user_quota(user_id)
        
        # Check daily request count
        daily_requests = int(self.redis.get(f"req:{user_id}:{today()}") or 0)
        if daily_requests >= quota.daily_request_limit:
            return {"allowed": False, "reason": "daily_request_limit", 
                    "resets_at": tomorrow_midnight()}
        
        # Check daily token count
        daily_tokens = int(self.redis.get(f"tok:{user_id}:{today()}") or 0)
        if daily_tokens + estimated_tokens > quota.daily_token_limit:
            return {"allowed": False, "reason": "daily_token_limit",
                    "current": daily_tokens, "limit": quota.daily_token_limit}
        
        # Check per-minute rate limit
        limiter = self._get_or_create_limiter(user_id, quota)
        if not limiter.is_allowed():
            return {"allowed": False, "reason": "rate_limit_per_minute",
                    "retry_after": 60}
        
        return {"allowed": True}
    
    def record_usage(self, user_id: str, tokens_used: int, cost_usd: float):
        today_key = today()
        self.redis.incr(f"req:{user_id}:{today_key}")
        self.redis.incrby(f"tok:{user_id}:{today_key}", tokens_used)
        self.redis.expire(f"req:{user_id}:{today_key}", 86400 * 2)  # Keep for 2 days
        self.redis.expire(f"tok:{user_id}:{today_key}", 86400 * 2)
```

---

## 4. Cost Budget Enforcement

```python
class CostBudget:
    """
    Hard cost limits to prevent runaway spending.
    Operates at multiple levels: per-request, per-user-day, system-wide.
    """
    
    def __init__(self, config: dict):
        self.max_cost_per_request = config["max_cost_per_request"]    # e.g., $0.50
        self.max_daily_per_user = config["max_daily_per_user"]         # e.g., $5.00
        self.max_daily_system = config["max_daily_system"]             # e.g., $500
        self.alert_threshold = config["alert_threshold"]               # e.g., 0.8 (80%)
    
    def check_and_reserve(
        self,
        user_id: str,
        estimated_cost: float
    ) -> dict:
        # Per-request limit
        if estimated_cost > self.max_cost_per_request:
            return {
                "allowed": False,
                "reason": f"Estimated cost ${estimated_cost:.4f} exceeds per-request limit"
            }
        
        # Per-user daily limit
        user_daily = self.get_user_daily_spend(user_id)
        if user_daily + estimated_cost > self.max_daily_per_user:
            return {
                "allowed": False,
                "reason": "Daily budget exceeded",
                "spent": user_daily,
                "limit": self.max_daily_per_user,
                "resets_at": "midnight UTC"
            }
        
        # System-wide daily limit
        system_daily = self.get_system_daily_spend()
        if system_daily + estimated_cost > self.max_daily_system:
            # Alert but may still allow (depending on policy)
            alert(f"System approaching daily limit: ${system_daily:.2f} / ${self.max_daily_system}")
        
        return {"allowed": True, "estimated_cost": estimated_cost}
```

---

## 5. Interview Questions

**Q: Why use token-based rate limiting instead of request-based for LLMs?**
A: Requests have wildly different costs depending on context length. A request with 100 tokens costs 50× less than one with 5,000 tokens, but both count as "1 request". Token-based limiting more accurately reflects actual cost and prevents users from gaming request limits by sending fewer, much larger requests.

**Q: What's the difference between a token bucket and a sliding window?**
A: A token bucket allows burst traffic (you can spend all accumulated tokens at once) and refills continuously. It's natural for scenarios where users need occasional bursts. A sliding window counts requests over a rolling time period and prevents any burst beyond the limit. Token buckets are more user-friendly; sliding windows are stricter about peak throughput.

**Q: How do you handle a user who hits their rate limit?**
A: Return HTTP 429 with headers: `Retry-After: <seconds>` (how long to wait), `X-RateLimit-Limit`, `X-RateLimit-Remaining`, `X-RateLimit-Reset`. In the response body, be specific about which limit was hit and when it resets. For the user experience, queue their request if they're slightly over limit and retry automatically in the background.
