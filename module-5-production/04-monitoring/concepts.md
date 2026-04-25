# Monitoring & Observability for AI Systems

## Why AI Systems Need Special Monitoring

Traditional software monitoring tracks: is the service up, is it fast, are there errors. AI systems need all of that plus a new dimension: **is it behaving correctly?**

```
TRADITIONAL MONITORING:             AI MONITORING:
──────────────────────────          ─────────────────────────────────────────
Uptime / health checks          +   Answer quality / hallucination rate
Latency (p50, p95, p99)         +   Token usage and cost per request
Error rate (HTTP 5xx)           +   User satisfaction (CSAT, escalation rate)
CPU / memory usage              +   Context window utilisation
Request throughput              +   Tool call success/failure rates
                                +   Prompt drift detection
                                +   Safety filter trigger rate
```

The hardest part: most AI failures look like successes from infrastructure metrics.

---

## 1. The Three Pillars

### Pillar 1: Logs

Structured, queryable records of what happened.

```python
import json
import logging
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any

@dataclass
class AgentLogEntry:
    timestamp: str
    level: str
    event_type: str     # "llm_call", "tool_call", "session_start", "error"
    trace_id: str       # Unique ID for full request trace
    span_id: str        # Unique ID for this specific event
    session_id: str
    user_id: str
    
    # LLM-specific
    model: Optional[str] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    cost_usd: Optional[float] = None
    latency_ms: Optional[float] = None
    
    # Tool-specific
    tool_name: Optional[str] = None
    tool_success: Optional[bool] = None
    
    # Quality
    confidence_score: Optional[float] = None
    
    metadata: Dict[str, Any] = None
    
    def to_json(self) -> str:
        return json.dumps(asdict(self), default=str)

# Good log entry:
entry = AgentLogEntry(
    timestamp=datetime.now().isoformat(),
    level="INFO",
    event_type="llm_call",
    trace_id="req_abc123",
    span_id="span_001",
    session_id="sess_xyz789",
    user_id="user_456",
    model="gpt-4o-mini",
    input_tokens=1250,
    output_tokens=180,
    cost_usd=0.0003,
    latency_ms=1200.0
)
```

**What to log — non-negotiables:**
- Every LLM call: model, tokens, cost, latency
- Every tool call: name, success/failure, duration
- Every session: user_id, start/end, total cost
- Every error: type, message, context (without sensitive data)
- Every guardrail trigger: type, action taken

**What NOT to log:**
- Raw user input (may contain PII)
- API keys or credentials
- Full conversation history in every log line

---

### Pillar 2: Metrics

Numeric, time-series measurements for dashboards and alerts.

```
KEY AI METRICS:

Golden Signals (for any service):
  latency          → response time distribution (p50, p95, p99)
  errors           → error rate (errors / total requests)
  throughput       → requests per second / minute
  saturation       → queue depth, worker utilisation

AI-Specific Metrics:
  cost             → $/request, $/user, $/day, $/month
  token_usage      → input/output tokens per request (average, p95)
  cache_hit_rate   → % of requests served from cache
  tool_success_rate → % of tool calls that succeed
  escalation_rate  → % of requests requiring human intervention
  response_quality → LLM-as-judge score (0-1, sampled)
  context_fill_pct → % of context window used per request
```

```python
from prometheus_client import Counter, Histogram, Gauge

# Counters (cumulative)
requests_total = Counter('agent_requests_total', 'Total requests', ['status', 'model'])
tokens_total = Counter('agent_tokens_total', 'Total tokens', ['type', 'model'])
cost_total = Counter('agent_cost_usd_total', 'Total cost USD', ['model'])
errors_total = Counter('agent_errors_total', 'Total errors', ['error_type'])

# Histograms (distributions)
request_latency = Histogram(
    'agent_request_latency_seconds',
    'Request latency',
    ['model'],
    buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0]
)

# Gauges (current value)
active_sessions = Gauge('agent_active_sessions', 'Currently active sessions')
queue_depth = Gauge('agent_queue_depth', 'Requests in queue')

# Usage:
def track_request(model: str, latency_s: float, tokens_in: int, tokens_out: int, cost: float):
    requests_total.labels(status="success", model=model).inc()
    tokens_total.labels(type="input", model=model).inc(tokens_in)
    tokens_total.labels(type="output", model=model).inc(tokens_out)
    cost_total.labels(model=model).inc(cost)
    request_latency.labels(model=model).observe(latency_s)
```

---

### Pillar 3: Traces

Distributed tracing shows the full journey of a request through every component.

```
request_id: req_abc123
  Duration: 2,850ms
  │
  ├── api_gateway: 45ms
  │
  ├── input_guardrails: 80ms
  │   ├── pii_check: 18ms ✓
  │   └── injection_detect: 62ms ✓
  │
  ├── rag_retrieval: 380ms
  │   ├── embed_query: 95ms
  │   └── vector_search: 285ms (returned 5 docs)
  │
  ├── reranking: 210ms
  │
  ├── llm_call: 1,650ms
  │   Model: gpt-4o-mini
  │   Tokens: 1,850 in / 220 out
  │   Cost: $0.000410
  │
  └── output_guardrails: 95ms
      └── pii_check: 95ms ✓
```

**Why traces matter:**
- Identify which component is the latency bottleneck
- Debug failures in complex multi-step pipelines
- See the full picture of what happened for a specific request

---

## 2. AI-Specific Monitoring

### 2.1 Quality Monitoring with LLM-as-Judge

Sample a subset of responses and evaluate them with a separate LLM:

```python
def evaluate_response_quality(
    question: str,
    response: str,
    context: str,
    sample_rate: float = 0.05  # Evaluate 5% of requests
) -> Optional[float]:
    """
    Use a separate LLM to judge response quality.
    Only called on a sample to control cost.
    """
    import random
    if random.random() > sample_rate:
        return None  # Skip this request
    
    evaluation_prompt = f"""Evaluate this AI response on a scale of 1-5.

Question: {question}
Context provided: {context[:500]}
Response: {response}

Rate on:
  1. Accuracy (is it factually correct given the context?)
  2. Completeness (does it fully answer the question?)
  3. Groundedness (only uses information from context, no hallucination?)
  4. Conciseness (appropriate length, no padding?)

Return JSON:
{{
    "accuracy": 1-5,
    "completeness": 1-5,
    "groundedness": 1-5,
    "conciseness": 1-5,
    "overall": 1-5,
    "issues": ["list of specific problems, if any"]
}}"""
    
    scores = llm_judge.json_complete(evaluation_prompt)
    
    # Log for quality tracking
    metrics.record("response_quality_score", scores["overall"], 
                   tags={"model": get_model_used()})
    
    return scores["overall"]
```

### 2.2 Prompt Drift Detection

Detect when model behaviour changes over time (e.g., after provider updates):

```python
class PromptDriftDetector:
    """
    Run a golden test suite regularly. Alert if scores drop.
    """
    def __init__(self, golden_dataset: list, threshold: float = 0.8):
        self.golden = golden_dataset  # [{input, expected_output}, ...]
        self.threshold = threshold
        self.baseline_score = None
    
    def evaluate(self) -> dict:
        scores = []
        for example in self.golden:
            response = agent.run(example["input"])
            score = similarity(response, example["expected_output"])
            scores.append(score)
        
        avg_score = sum(scores) / len(scores)
        
        if self.baseline_score is None:
            self.baseline_score = avg_score
        
        drift = self.baseline_score - avg_score
        
        return {
            "current_score": avg_score,
            "baseline_score": self.baseline_score,
            "drift": drift,
            "alert": drift > 0.1  # Alert if >10% degradation
        }
```

---

## 3. Alerting Strategy

### Alert Hierarchy

```
CRITICAL (page immediately):
  Error rate > 10%
  P99 latency > 30s
  Service completely down (health check failing)
  Cost spike > 5× baseline in 15 minutes

HIGH (notify within 15 minutes):
  P95 latency > 10s
  Error rate > 5%
  Cache hit rate < 10% (unexpected miss)
  LLM quality score < 3.5/5

MEDIUM (notify within 1 hour):
  P50 latency > 3s
  Escalation rate > 25%
  Tool failure rate > 20%
  Daily cost > budget threshold

LOW (daily digest):
  Response quality trend declining
  Token usage trend increasing
  Cache hit rate degrading slowly
```

### Alert Anti-Patterns

```
❌ Alert on every error → Alert fatigue (ignore all alerts)
✅ Alert on error rate (errors / total, not absolute count)

❌ Alert on p50 latency → Not sensitive enough to tail issues
✅ Alert on p95 or p99 latency

❌ Same alert threshold for all hours → Noisy during low traffic
✅ Dynamic thresholds based on baseline for time-of-day

❌ Alert without runbook → On-call doesn't know what to do
✅ Every alert links to a runbook with diagnosis steps
```

---

## 4. Cost Monitoring

Track spend at every level:

```python
class CostMonitor:
    def __init__(self, budgets: dict):
        self.budgets = budgets  # {user_id: daily_budget, team: monthly_budget}
        self.db = CostDatabase()
    
    def record_request_cost(
        self,
        user_id: str,
        model: str,
        input_tokens: int,
        output_tokens: int
    ) -> float:
        cost = calculate_cost(model, input_tokens, output_tokens)
        self.db.insert(user_id=user_id, cost=cost, model=model)
        
        # Check per-user daily budget
        daily_spend = self.db.get_user_spend_today(user_id)
        user_budget = self.budgets.get(user_id, self.budgets.get("default"))
        
        if daily_spend > user_budget * 0.9:
            self.alert(f"User {user_id} at {daily_spend/user_budget:.0%} of daily budget")
        
        return cost
    
    def get_cost_breakdown(self, period: str = "today") -> dict:
        return {
            "total_usd": self.db.total_cost(period),
            "by_model": self.db.cost_by_model(period),
            "by_user": self.db.cost_by_user(period),
            "projected_monthly": self.db.project_monthly()
        }
```

---

## 5. Interview Questions

**Q: What metrics would you monitor for a production AI agent?**
A: The four golden signals (latency, errors, throughput, saturation) plus AI-specific: cost per request, token usage distribution, cache hit rate, tool call success rate, escalation rate, and sampled response quality (LLM-as-judge). Cost and quality metrics are what differentiate AI monitoring from standard service monitoring.

**Q: How do you detect quality degradation in an LLM service?**
A: LLM-as-judge on a sampled percentage of requests (5-10%) scores responses on accuracy, completeness, and groundedness. This feeds a time-series metric. Additionally, a golden test suite runs on a schedule (every 6 hours) to detect prompt drift. User signals (escalation rate, negative feedback) provide a lagging indicator.

**Q: What is distributed tracing and why is it important for AI systems?**
A: Distributed tracing captures the full journey of a request through every component, with timing data at each step. For AI systems with multiple components (guardrails, retrieval, reranking, LLM, post-processing), it's the only way to identify which component is the latency bottleneck, debug which step caused a failure, and understand the complete cost breakdown per request.
