# Error Handling & Resilience in Production AI Systems

## Why Error Handling is Different for AI Systems

Traditional software has deterministic failure modes: null pointers, network timeouts, invalid input. AI systems add a new category: **non-deterministic, semantic failures**.

```
TRADITIONAL FAILURES:             AI SYSTEM FAILURES:
───────────────────────           ────────────────────────────────────────
NullPointerException         →    Confident-sounding wrong answer
ConnectionTimeout            →    Partial completion (stopped mid-sentence)
InvalidInputError            →    Prompt injection (adversarial input)
ResourceExhausted            →    Repetition loops (generating same content forever)
                                  Hallucination (fabricated citations)
                                  Context confusion (mixing up two users)
                                  Silent degradation (correct format, wrong content)
```

The hardest failures are the ones that look like success.

---

## 1. Failure Taxonomy

### 1.1 Provider-Side Failures

```
Rate Limit (429)     → LLM provider throttling your requests
Service Unavailable  → Provider outage
Context Length Error → Input + output exceeds model's context window
Content Policy Error → Input was flagged by provider's safety system
Timeout              → Request took too long (provider-side)
```

### 1.2 Application-Side Failures

```
Tool Execution Error → Your tool threw an exception
Budget Exceeded      → Request would exceed cost limit
Validation Error     → LLM output didn't match expected schema
Infinite Loop        → Agent exceeded max_iterations
Memory Overflow      → Context window management failed
```

### 1.3 Semantic Failures (Hardest)

```
Hallucination        → Response is fluent but factually wrong
Silent Degradation   → Correct format, subtly incorrect content
Prompt Injection     → Adversarial input hijacked agent behaviour
Context Confusion    → Agent lost track of the original goal
Goal Drift           → Agent is working toward wrong objective
```

---

## 2. Retry Strategies

### Exponential Backoff with Jitter

```python
import asyncio
import random

async def retry_with_backoff(
    fn,
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    retryable_exceptions: tuple = (RateLimitError, ServiceUnavailableError)
):
    """
    Retry with exponential backoff and jitter.
    
    Backoff schedule:
      Attempt 1: 0s (immediate)
      Attempt 2: ~1s + jitter
      Attempt 3: ~2s + jitter
      Attempt 4: ~4s + jitter (max_retries=3, so stops here)
    """
    for attempt in range(max_retries + 1):
        try:
            return await fn()
        except retryable_exceptions as e:
            if attempt == max_retries:
                raise  # Exhausted retries, propagate
            
            # Calculate delay: exponential + jitter
            delay = min(base_delay * (2 ** attempt), max_delay)
            jitter = random.uniform(0, delay * 0.1)  # 10% jitter
            wait_time = delay + jitter
            
            print(f"Attempt {attempt + 1} failed: {e}. Retrying in {wait_time:.1f}s...")
            await asyncio.sleep(wait_time)
        except Exception as e:
            raise  # Non-retryable, propagate immediately
```

### What to Retry vs What NOT to Retry

```
ALWAYS RETRY:
  429 Rate Limit        → Wait and retry
  503 Service Unavail   → Transient, retry
  Connection timeout    → Transient, retry
  
RETRY WITH LIMIT:
  500 Internal Error    → May be transient, retry 1-2 times
  Tool execution error  → Depends on error type
  
NEVER RETRY:
  400 Bad Request       → Fix the request
  401 Unauthorized      → Fix the API key
  Context length        → Fix the input (can't retry same input)
  Content policy        → Fix the prompt
  Budget exceeded       → Don't spend more money
```

---

## 3. Circuit Breaker Pattern

Prevents cascading failures by temporarily stopping requests to a failing service.

```
States:
  CLOSED  → Normal operation. Requests pass through.
  OPEN    → Service is failing. Requests blocked immediately.
  HALF-OPEN → Testing recovery. One request let through.

Transitions:
  CLOSED → OPEN:      failure_count >= threshold
  OPEN → HALF-OPEN:   after recovery_timeout seconds
  HALF-OPEN → CLOSED: test request succeeds
  HALF-OPEN → OPEN:   test request fails
```

```python
import threading
import time

class CircuitBreaker:
    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: float = 60.0,
        expected_exception: type = Exception
    ):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.expected_exception = expected_exception
        
        self._state = "CLOSED"
        self._failure_count = 0
        self._last_failure_time = 0.0
        self._lock = threading.Lock()
    
    def call(self, func, *args, **kwargs):
        state = self._get_state()
        
        if state == "OPEN":
            raise CircuitOpenError(f"Circuit is OPEN (too many failures)")
        
        try:
            result = func(*args, **kwargs)
            self._on_success()
            return result
        except self.expected_exception as e:
            self._on_failure()
            raise
    
    def _get_state(self) -> str:
        with self._lock:
            if self._state == "OPEN":
                if time.monotonic() - self._last_failure_time >= self.recovery_timeout:
                    self._state = "HALF_OPEN"
            return self._state
    
    def _on_success(self):
        with self._lock:
            self._failure_count = 0
            if self._state == "HALF_OPEN":
                self._state = "CLOSED"
                print("Circuit HALF_OPEN → CLOSED (recovery successful)")
    
    def _on_failure(self):
        with self._lock:
            self._failure_count += 1
            self._last_failure_time = time.monotonic()
            if self._failure_count >= self.failure_threshold:
                self._state = "OPEN"
                print(f"Circuit CLOSED → OPEN ({self._failure_count} failures)")
```

---

## 4. Fallback Chains

When primary fails, try secondary. Never fail silently.

```python
class FallbackChain:
    """
    Try providers in order. Log each failure. Return first success.
    
    Usage:
        chain = FallbackChain([
            {"name": "gpt-4o", "fn": call_openai_4o},
            {"name": "claude-3-sonnet", "fn": call_anthropic},
            {"name": "gpt-4o-mini", "fn": call_openai_mini},
            {"name": "local-llama", "fn": call_local_llm}
        ])
        result = chain.run(messages)
    """
    def __init__(self, providers: list, logger=None):
        self.providers = providers
        self.logger = logger or print
    
    def run(self, messages: list, **kwargs) -> tuple:
        errors = []
        
        for provider in self.providers:
            try:
                result = provider["fn"](messages, **kwargs)
                
                if len(errors) > 0:
                    self.logger(f"Fell back to {provider['name']} after {len(errors)} failures")
                
                return result, provider["name"]
            
            except Exception as e:
                errors.append(f"{provider['name']}: {str(e)}")
                self.logger(f"Provider {provider['name']} failed: {e}")
        
        raise AllProvidersFailedError(
            f"All {len(self.providers)} providers failed:\n" + "\n".join(errors)
        )
```

---

## 5. Graceful Degradation

System should provide reduced-quality service rather than total failure.

```
FULL SERVICE:
  RAG retrieval + Reranking + GPT-4o + Post-processing
  Latency: 3-5s, Cost: $0.01/req

DEGRADED MODE 1 (vector DB down):
  RAG falls back to keyword search
  LLM: GPT-4o
  Latency: 2s, Quality: -15%

DEGRADED MODE 2 (primary LLM down):
  RAG: full pipeline
  LLM: GPT-4o-mini (fallback)
  Latency: 2s, Quality: -20%

DEGRADED MODE 3 (all LLMs down):
  Return: "Service temporarily limited. Here are relevant docs: ..."
  Static responses from knowledge base

MINIMUM VIABLE RESPONSE:
  "Our service is experiencing issues. Please try again in a few minutes."
```

---

## 6. Handling Context Length Errors

```python
def handle_context_length_error(messages: list, error: ContextLengthError) -> str:
    """
    Strategy when context exceeds model's context window.
    
    Priority order:
    1. Compress conversation history (summarise old messages)
    2. Truncate RAG context (fewer retrieved chunks)
    3. Use model with larger context window
    4. Split into multiple requests
    """
    # Strategy 1: Compress history
    system_messages = [m for m in messages if m["role"] == "system"]
    conversation = [m for m in messages if m["role"] != "system"]
    
    if len(conversation) > 6:
        # Summarise older messages
        old = conversation[:-6]
        recent = conversation[-6:]
        
        summary = llm_summarise_messages(old, model="gpt-4o-mini")
        compressed = system_messages + [
            {"role": "system", "content": f"[Conversation summary]: {summary}"}
        ] + recent
        
        return llm_complete(compressed)
    
    # Strategy 2: Truncate RAG context in system prompt
    # ... (reduce retrieved chunks)
    
    # Strategy 3: Switch to larger context model
    return llm_complete(messages, model="gpt-4-turbo")  # 128K context
```

---

## 7. Agent Loop Error Recovery

```python
def run_agent_with_recovery(task: str, max_iterations: int = 15) -> str:
    messages = [system_message, {"role": "user", "content": task}]
    error_count = 0
    MAX_ERRORS = 3
    
    for iteration in range(max_iterations):
        try:
            response = llm_call(messages)
            
            if response.finish_reason == "stop":
                return response.content
            
            # Execute tools
            for tool_call in response.tool_calls:
                try:
                    result = execute_tool(tool_call)
                    messages.append(tool_result_message(tool_call.id, result))
                    error_count = 0  # Reset on success
                    
                except ToolExecutionError as e:
                    error_count += 1
                    error_msg = f"Tool '{tool_call.function.name}' failed: {str(e)}"
                    messages.append(tool_result_message(tool_call.id, error_msg))
                    
                    if error_count >= MAX_ERRORS:
                        return f"Unable to complete task: too many tool errors. Last error: {e}"
        
        except RateLimitError:
            time.sleep(exponential_backoff(iteration))
            continue
        
        except ContextLengthError:
            messages = compress_messages(messages)
            continue
    
    return "Task incomplete: maximum iterations reached."
```

---

## 8. Error Observability

Errors are only useful if they're observable. Log everything.

```python
@dataclass
class ErrorEvent:
    timestamp: datetime
    error_type: str
    error_message: str
    agent_id: str
    session_id: str
    retry_count: int
    was_recovered: bool
    fallback_used: Optional[str]
    context: dict  # snapshot of relevant state

def log_error(error: Exception, context: dict) -> ErrorEvent:
    event = ErrorEvent(
        timestamp=datetime.now(),
        error_type=type(error).__name__,
        error_message=str(error),
        agent_id=context.get("agent_id"),
        session_id=context.get("session_id"),
        retry_count=context.get("retry_count", 0),
        was_recovered=context.get("recovered", False),
        fallback_used=context.get("fallback_provider"),
        context=sanitize_context(context)  # Remove sensitive data
    )
    
    # Ship to observability platform
    structured_log(event)
    
    # Increment metrics
    metrics.increment("error_total", tags={
        "type": event.error_type,
        "agent": event.agent_id,
        "recovered": str(event.was_recovered)
    })
    
    return event
```

---

## 9. Interview Questions

**Q: How do you handle LLM rate limits in production?**
A: Three-layer defence: (1) client-side rate limiter — track tokens-per-minute and queue requests approaching the limit; (2) exponential backoff with jitter on 429 responses; (3) fallback chain to alternate providers when primary is consistently rate-limited. Additionally, batch requests where possible and cache identical requests.

**Q: What is the difference between a circuit breaker and retry logic?**
A: Retry logic handles individual request failures by waiting and trying again. A circuit breaker monitors the failure rate across all requests and, when it exceeds a threshold, stops sending requests entirely for a period. The circuit breaker prevents wasted compute and protects the downstream service from being overwhelmed by retries — retries alone can cause a "thundering herd" that worsens an outage.

**Q: How do you handle an agent that gets stuck in a loop?**
A: Three mechanisms: (1) max_iterations hard limit (always); (2) loop detection — hash the last N tool calls, if a cycle is detected inject a message asking the agent to take a different approach; (3) progress tracking — if the agent has been on the same step for more than N iterations without advancing, signal that the task cannot be completed with available tools.
