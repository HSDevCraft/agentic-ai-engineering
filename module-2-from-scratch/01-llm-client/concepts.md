# Building an LLM Client Abstraction

## Why Build an Abstraction Layer?

Calling OpenAI directly is simple. Calling OpenAI, Anthropic, Gemini, and local models with a unified interface — without rewriting your agent code — is the engineering challenge.

```
WITHOUT ABSTRACTION:
  openai_agent.py    → calls OpenAI directly
  anthropic_agent.py → calls Anthropic directly
  Each uses different APIs, message formats, error types

WITH ABSTRACTION:
  agent.py → calls LLMClient
  LLMClient → routes to OpenAI / Anthropic / Gemini / Local
  Switching models = changing one config line
```

The abstraction layer is the foundation everything else builds on.

---

## 1. What the Client Must Handle

### 1.1 Provider Differences

Every LLM provider has slightly different APIs:

| Feature | OpenAI | Anthropic | Gemini |
|---------|--------|-----------|--------|
| Message format | `{role, content}` | `{role, content}` + separate `system` | `{parts: [{text}]}` |
| System prompt | First message or `system` param | Separate `system` param | `system_instruction` |
| Tool format | `tools` array with JSON Schema | `tools` array | `tools` with `function_declarations` |
| Streaming | `stream=True` → SSE chunks | `stream=True` → SSE chunks | Different chunk format |
| Token counting | `usage.prompt_tokens` | `usage.input_tokens` | `usage_metadata.prompt_token_count` |
| Error types | `openai.APIError` | `anthropic.APIError` | `google.api_core.exceptions` |

The abstraction must normalise all of this.

### 1.2 Operational Concerns

Beyond API differences, a production client must handle:

- **Retries with backoff** — transient network failures, rate limits (429s)
- **Timeouts** — prevent hanging requests
- **Cost tracking** — count tokens, calculate spend per request
- **Caching** — identical calls should return cached results
- **Fallback** — if primary provider fails, try secondary
- **Rate limiting** — stay within per-minute token limits
- **Logging** — trace every call for debugging and monitoring

---

## 2. Unified Message Format

Design a single internal message format that can be serialised to any provider:

```python
@dataclass
class Message:
    role: str       # "system" | "user" | "assistant" | "tool"
    content: str
    tool_calls: Optional[List[ToolCall]] = None
    tool_call_id: Optional[str] = None   # for tool result messages
    name: Optional[str] = None            # for named tools

# To OpenAI format:
def to_openai(msg: Message) -> dict:
    d = {"role": msg.role, "content": msg.content}
    if msg.tool_calls:
        d["tool_calls"] = [tc.to_openai() for tc in msg.tool_calls]
    if msg.tool_call_id:
        d["tool_call_id"] = msg.tool_call_id
    return d

# To Anthropic format:
def to_anthropic(msg: Message) -> dict:
    # Anthropic doesn't support "system" in messages array
    # system messages are passed separately
    role = "user" if msg.role in ("system", "tool") else msg.role
    return {"role": role, "content": msg.content}
```

---

## 3. Retry Strategy

Network calls fail. LLM APIs rate-limit. Your client must be resilient.

### Exponential Backoff with Jitter

```
Attempt 1: immediate
Attempt 2: wait 1s  + random(0, 0.5)s
Attempt 3: wait 2s  + random(0, 1)s
Attempt 4: wait 4s  + random(0, 2)s
Attempt 5: wait 8s  + random(0, 4)s
→ Give up, raise exception
```

**Why jitter?** Without it, all retrying clients hit the provider simultaneously after a rate limit, causing a "thundering herd" — all retries fail again. Jitter spreads retries over time.

### Which errors to retry:

```python
RETRYABLE = {
    429,   # Rate limit — backoff and retry
    500,   # Internal server error — transient
    502,   # Bad gateway — transient
    503,   # Service unavailable — transient
    504,   # Gateway timeout — transient
}

NON_RETRYABLE = {
    400,   # Bad request — your code is wrong, retry won't help
    401,   # Unauthorized — fix your API key
    403,   # Forbidden — no permission, retry won't help
    404,   # Not found — wrong endpoint
}
```

---

## 4. Token Counting and Cost Tracking

Every production client must track token usage to manage costs.

### Per-Request Tracking

```python
@dataclass
class LLMUsage:
    input_tokens: int
    output_tokens: int
    model: str
    latency_ms: float
    cost_usd: float
    cached: bool = False

PRICING = {
    "gpt-4o":       {"input": 0.005,   "output": 0.015},    # per 1K tokens
    "gpt-4o-mini":  {"input": 0.00015, "output": 0.0006},
    "claude-3-sonnet": {"input": 0.003, "output": 0.015},
    "claude-3-haiku":  {"input": 0.00025, "output": 0.00125},
}

def calculate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    p = PRICING.get(model, {"input": 0.001, "output": 0.002})
    return (input_tokens * p["input"] + output_tokens * p["output"]) / 1000
```

### Session/User Aggregation

```python
class CostTracker:
    def __init__(self, budget_usd: float):
        self.budget = budget_usd
        self.spent = 0.0
        self.calls = []
    
    def record(self, usage: LLMUsage):
        self.spent += usage.cost_usd
        self.calls.append(usage)
        if self.spent > self.budget:
            raise BudgetExceededError(f"Spent ${self.spent:.4f} of ${self.budget}")
    
    def summary(self) -> dict:
        return {
            "total_calls": len(self.calls),
            "total_input_tokens": sum(c.input_tokens for c in self.calls),
            "total_output_tokens": sum(c.output_tokens for c in self.calls),
            "total_cost_usd": self.spent,
            "by_model": {}  # group by model
        }
```

---

## 5. Response Caching

Identical prompts to the same model produce identical (or near-identical) results. Caching saves both cost and latency.

### Cache Key Design

```python
import hashlib

def cache_key(messages: List[Message], model: str, temperature: float) -> str:
    # Only cache deterministic calls (temperature=0)
    if temperature > 0:
        return None
    
    content = json.dumps({
        "messages": [m.to_dict() for m in messages],
        "model": model
    }, sort_keys=True)
    
    return hashlib.sha256(content.encode()).hexdigest()
```

### Semantic Cache

For non-zero temperature or semantically similar (but not identical) prompts:

```python
def semantic_cache_lookup(query: str, cache_store: list, threshold=0.95) -> Optional[str]:
    query_emb = embed(query)
    for stored_emb, stored_response in cache_store:
        sim = cosine_similarity(query_emb, stored_emb)
        if sim >= threshold:
            return stored_response  # Cache hit
    return None  # Cache miss
```

---

## 6. Fallback Chain

Primary provider down? Fallback to secondary automatically.

```
gpt-4o (primary)
    → fail (429 / 500 / timeout)
claude-3-sonnet (secondary)
    → fail
gpt-4o-mini (tertiary, degraded quality)
    → fail
local Llama 3.1 (last resort)
```

```python
class FallbackClient:
    def __init__(self, providers: List[LLMClient]):
        self.providers = providers
    
    def complete(self, messages, **kwargs):
        errors = []
        for client in self.providers:
            try:
                return client.complete(messages, **kwargs)
            except (RateLimitError, ServiceUnavailableError) as e:
                errors.append(f"{client.model}: {e}")
                continue
        raise AllProvidersFailedError(f"All providers failed: {errors}")
```

---

## 7. Streaming

Streaming returns tokens as they're generated — dramatically improves perceived latency for long responses.

```
WITHOUT STREAMING:     WITH STREAMING:
Request ─────────────► Request ──────────────►
                        Token1 ◄─────────────
wait 3-10 seconds       Token2 ◄─────────────
                        Token3 ◄─────────────
Response ◄────────────  ...
                        Fin ◄─────────────────
```

For agent loops, streaming is most valuable at the final response step (when showing to the user). Intermediate reasoning steps don't need streaming.

---

## 8. Interface Design Principles

```python
class LLMClient(ABC):
    
    @abstractmethod
    def complete(
        self,
        messages: List[Message],
        model: str = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        tools: List[dict] = None,
        stream: bool = False
    ) -> LLMResponse:
        """Synchronous completion."""
    
    @abstractmethod
    async def acomplete(self, ...) -> LLMResponse:
        """Async completion (for production use)."""
    
    @abstractmethod
    def stream(self, ...) -> Generator[str, None, None]:
        """Streaming completion."""
```

**Design rules:**
- Keep the interface minimal — add parameters only when needed
- Use sensible defaults for all optional parameters
- Return a normalised `LLMResponse` — never return raw provider response
- Raise normalised exceptions — never let provider-specific errors escape the client

---

## 9. Interview Questions

**Q: Why build an abstraction layer instead of calling OpenAI directly?**
A: Provider independence (swap models without changing agent code), operational concerns (retries, fallback, caching all in one place), and testability (mock the interface in tests without hitting the API).

**Q: How do you handle rate limits in production?**
A: Exponential backoff with jitter on 429 errors, combined with a token-per-minute rate limiter at the client level that queues requests when approaching the limit, and a fallback chain to alternative providers when the primary is consistently failing.

**Q: How would you add streaming support to an agent?**
A: For intermediate steps (tool calls, reasoning), streaming isn't useful because the agent needs the complete response to decide on the next action. For the final user-facing response, stream tokens directly to the client using server-sent events (FastAPI StreamingResponse or WebSocket). The agent loop stays synchronous; only the last step switches to streaming.
