# Production System Design: GenAI & Agentic AI — Part 2
## Data Layer, Scalability, Reliability, Cost, Deployment

---

## 4. Data Layer

### 4.1 Vector Database Architecture

#### Embedding Pipeline
```
Source Documents
      │
      ▼
┌─────────────┐
│ 1. LOADER   │  Confluence, SharePoint, S3, APIs
└─────┬───────┘
      ▼
┌─────────────┐
│ 2. PARSER   │  PDF → text, HTML → text
│  (pypdf)    │
└─────┬───────┘
      ▼
┌─────────────┐
│ 3. CHUNKER  │  512 tokens, 64 overlap
└─────┬───────┘
      ▼
┌─────────────┐
│ 4. EMBEDDER │  text-embedding-3-small (1536 dim)
│  (batch 100)│  or BGE-small (384 dim, local)
└─────┬───────┘
      ▼
┌─────────────┐
│ 5. STORE    │  Vector + metadata (source, date, access)
│  (Pinecone) │
└─────────────┘
```

#### Chunking Strategies

| Strategy | Size | Overlap | Best For | Trade-off |
|----------|------|---------|----------|-----------|
| Fixed | 512 tok | 64 tok | General | May split mid-sentence |
| Sentence | Variable | 0 | FAQ, dialogue | Uneven sizes |
| Semantic | Variable | 0 | Technical docs | Slower |
| Hierarchical | 128+512 | 0 | Complex docs | 2x storage |

#### Hierarchical Chunking (Best Practice)
```
┌────────────────────────────────────────────────────────┐
│ PARENT CHUNK (512 tokens) — stored for generation     │
│ ┌────────────┐ ┌────────────┐ ┌────────────┐         │
│ │Child 1     │ │Child 2     │ │Child 3     │ (128 tok)│
│ │(search)    │ │(search)    │ │(search)    │         │
│ └────────────┘ └────────────┘ └────────────┘         │
└────────────────────────────────────────────────────────┘

At retrieval:
  1. Search using CHILD embeddings (precise match)
  2. Return PARENT text to LLM (full context)
```

### 4.2 RAG Architecture

#### Full RAG Pipeline
```
User Query: "What's our refund policy for digital products?"
      │
      ▼
┌────────────────────────────────────────────────────────┐
│ 1. QUERY UNDERSTANDING                                  │
│ ───────────────────────                                │
│ Query Rewriter (LLM):                                  │
│   Original: "refund policy digital products"           │
│   Expanded: "refund return money back digital software │
│             ebook policy terms conditions"             │
└─────┬──────────────────────────────────────────────────┘
      ▼
┌────────────────────────────────────────────────────────┐
│ 2. HYBRID RETRIEVAL                                     │
│ ──────────────────────                                 │
│ ┌─────────────────┐    ┌─────────────────┐            │
│ │ DENSE (Vector)  │    │ SPARSE (BM25)   │            │
│ │ Pinecone        │    │ Elasticsearch   │            │
│ │                 │    │                 │            │
│ │ Doc A: 0.89     │    │ Doc C: 15.2     │            │
│ │ Doc B: 0.85     │    │ Doc A: 12.1     │            │
│ │ Doc C: 0.82     │    │ Doc D: 10.5     │            │
│ └────────┬────────┘    └────────┬────────┘            │
│          └───────┬──────────────┘                      │
│                  ▼                                      │
│          ┌─────────────┐                               │
│          │ RRF MERGE   │ score = Σ 1/(k+rank)         │
│          │ Top 20      │                               │
│          └─────────────┘                               │
└─────┬──────────────────────────────────────────────────┘
      ▼
┌────────────────────────────────────────────────────────┐
│ 3. RERANKING                                            │
│ ────────────────                                       │
│ Model: bge-reranker-v2-m3                              │
│ Input: (query, doc) pairs                              │
│ Output: relevance 0-1                                  │
│                                                         │
│ Doc A: 0.94 ✓  Doc C: 0.87 ✓  Doc B: 0.45 ✗           │
│ Return top 5 above threshold (0.5)                     │
└─────┬──────────────────────────────────────────────────┘
      ▼
┌────────────────────────────────────────────────────────┐
│ 4. GENERATION                                           │
│ ──────────────                                         │
│ Prompt:                                                 │
│   System: Answer using ONLY provided context.          │
│           Cite as [1], [2].                            │
│   Context: [1] From refund-policy.pdf: "..."           │
│            [2] From terms.pdf: "..."                   │
│   Question: {user_query}                               │
│                                                         │
│ Model: gpt-4o-mini                                     │
└────────────────────────────────────────────────────────┘
```

#### Why Hybrid Retrieval?

| Query Type | Dense Only | BM25 Only | Hybrid |
|------------|-----------|-----------|--------|
| "how do I cancel" | ✓ Good | ✗ Poor | ✓ Best |
| "order #12345" | ✗ Poor | ✓ Good | ✓ Best |
| "refund policy" | ✓ Good | ✓ Good | ✓ Best |

**Rule:** Dense for semantics, BM25 for exact terms. Always use both in production.

### 4.3 Data Freshness Strategies

```
┌────────────────────────────────────────────────────────┐
│ STRATEGY 1: WEBHOOK (Real-time)                         │
│ ─────────────────────────────────                      │
│ Confluence edit → webhook → Lambda → Vector DB update  │
│ Latency: < 5 min                                       │
│ Best for: Critical docs (policies, pricing)            │
└────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────┐
│ STRATEGY 2: DELTA SYNC (Near real-time)                 │
│ ─────────────────────────────────                      │
│ Every 15 min:                                           │
│   1. Query docs modified since last_sync               │
│   2. Hash compare: skip unchanged                      │
│   3. Re-embed only changed docs                        │
│ Latency: 15-30 min                                     │
│ Best for: Standard docs                                │
└────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────┐
│ STRATEGY 3: FULL REBUILD (Batch)                        │
│ ─────────────────────────────────                      │
│ Nightly at 2am:                                         │
│   1. Crawl all sources                                 │
│   2. Rebuild entire index                              │
│   3. Blue-green swap                                   │
│ Latency: Up to 24h                                     │
│ Best for: Consistency guarantee                        │
└────────────────────────────────────────────────────────┘

RECOMMENDED: Hybrid approach
  • Critical docs: webhook
  • Standard docs: delta sync (15 min)
  • Full rebuild: weekly (catch drift)
```

---

## 5. Scalability & Performance

### 5.1 Caching Architecture

```
Request
   │
   ▼
┌────────────────────────────────────────────────────────┐
│ LAYER 1: EXACT CACHE (Redis)                            │
│ ────────────────────────────                           │
│ Key:   hash(query + context + model)                   │
│ TTL:   1 hour                                          │
│ Hit:   10-20%                                          │
│ Latency: < 5ms                                         │
└─────┬──────────────────────────────────────────────────┘
      │ Miss
      ▼
┌────────────────────────────────────────────────────────┐
│ LAYER 2: SEMANTIC CACHE (Vector)                        │
│ ────────────────────────────────                       │
│ Key:   embedding(query)                                │
│ Match: cosine > 0.95                                   │
│ TTL:   1 hour                                          │
│ Hit:   20-35%                                          │
│ Latency: < 50ms                                        │
│                                                         │
│ Example:                                                │
│   Cached: "How do I reset my password?"                │
│   New:    "Password reset instructions"                │
│   Similarity: 0.97 → HIT                               │
└─────┬──────────────────────────────────────────────────┘
      │ Miss
      ▼
┌────────────────────────────────────────────────────────┐
│ LAYER 3: RAG CACHE (Retrieval only)                     │
│ ────────────────────────────────                       │
│ Key:   rounded_embedding[:32]                          │
│ Value: chunk_ids + scores                              │
│ TTL:   15 min (shorter for freshness)                  │
│ Benefit: Skip retrieval, still call LLM                │
│ Latency saved: 300-500ms                               │
└─────┬──────────────────────────────────────────────────┘
      │ Miss
      ▼
Full pipeline execution → Cache result
```

### 5.2 Load Balancing

```
                    Incoming Requests
                           │
                           ▼
┌──────────────────────────────────────────────────────┐
│              LOAD BALANCER (nginx/ALB)                │
│ • Health checks on /health                           │
│ • Least-connections algorithm                        │
│ • Sticky sessions for WebSocket streaming            │
└──────────────────────────────────────────────────────┘
                           │
        ┌──────────────────┼──────────────────┐
        ▼                  ▼                  ▼
  ┌──────────┐       ┌──────────┐       ┌──────────┐
  │ API Srv 1│       │ API Srv 2│       │ API Srv N│
  │ (FastAPI)│       │ (FastAPI)│       │ (FastAPI)│
  └────┬─────┘       └────┬─────┘       └────┬─────┘
       └──────────────────┼──────────────────┘
                          │
                          ▼
┌──────────────────────────────────────────────────────┐
│                 REQUEST QUEUE (SQS/Redis)             │
│ • Absorbs traffic spikes                             │
│ • Dead-letter queue for failed jobs                  │
│ • Priority: paid > free users                        │
└──────────────────────────────────────────────────────┘
                          │
        ┌─────────────────┼─────────────────┐
        ▼                 ▼                 ▼
  ┌──────────┐      ┌──────────┐      ┌──────────┐
  │ Worker 1 │      │ Worker 2 │      │ Worker N │
  │ (LLM call│      │ (LLM call│      │ (LLM call│
  │  + tools)│      │  + tools)│      │  + tools)│
  └──────────┘      └──────────┘      └──────────┘
```

### 5.3 Latency Optimization

#### Latency Budget (Target: < 3s total)
```
┌────────────────────────────────────────┐
│ Component         │ Budget   │ Actual  │
├───────────────────┼──────────┼─────────│
│ API Gateway       │  50ms    │  30ms   │
│ Cache check       │  50ms    │  40ms   │
│ Query rewrite     │ 200ms    │ 180ms   │
│ Retrieval         │ 350ms    │ 300ms   │
│ Reranking         │ 200ms    │ 180ms   │
│ Generation        │ 1500ms   │ 1400ms  │
│ Guardrails        │ 100ms    │  80ms   │
│ Overhead          │ 200ms    │ 150ms   │
├───────────────────┼──────────┼─────────│
│ TOTAL             │ 2650ms   │ 2360ms ✓│
└────────────────────────────────────────┘
```

#### Optimization Techniques

| Technique | Latency Saved | Trade-off |
|-----------|--------------|-----------|
| Streaming | Perceived -50% | Complex client |
| Parallel tools | ~60% | Memory usage |
| Semantic cache | ~80% (on hit) | Storage cost |
| Smaller model | ~50% | Quality |
| Skip reranker | ~200ms | Quality |
| Pre-compute embeddings | ~100ms | Staleness |

---

## 6. Reliability & Safety

### 6.1 Guardrails Architecture

```
User Input
    │
    ▼
┌────────────────────────────────────────────────────────┐
│               INPUT GUARDRAILS                          │
│ ───────────────────────────                            │
│ 1. Length check        (< 10K chars)         < 1ms    │
│ 2. PII detection       (regex + ML)          ~20ms    │
│ 3. Injection detect    (classifier)          ~50ms    │
│ 4. Content filter      (toxicity)            ~30ms    │
│                                                         │
│ Action: BLOCK → return error (no LLM cost)             │
│         MASK  → redact PII, continue                   │
│         PASS  → continue to LLM                        │
└─────┬──────────────────────────────────────────────────┘
      │
      ▼
[LLM GENERATION]
      │
      ▼
┌────────────────────────────────────────────────────────┐
│               OUTPUT GUARDRAILS                         │
│ ───────────────────────────                            │
│ 1. PII in output       (mask before return)            │
│ 2. Toxicity check      (block harmful)                 │
│ 3. Hallucination check (verify claims)       ~200ms   │
│ 4. Format validation   (JSON schema)         < 5ms    │
│                                                         │
│ Action: BLOCK  → return safe fallback                  │
│         RETRY  → regenerate with stricter prompt       │
│         PASS   → return to user                        │
└────────────────────────────────────────────────────────┘
```

#### Hallucination Mitigation Strategies

| Strategy | Effectiveness | Cost |
|----------|--------------|------|
| RAG with citations | High | Medium |
| Confidence threshold | Medium | Low |
| Self-consistency (3x) | High | 3x |
| Fact verification tool | High | +1 LLM call |
| Output schema enforcement | Medium | Low |

### 6.2 Circuit Breaker Pattern

```
                    Request
                       │
                       ▼
┌──────────────────────────────────────────────────────┐
│                CIRCUIT BREAKER                        │
│                                                       │
│  State: CLOSED (normal)                              │
│     │                                                │
│     ▼                                                │
│  [Try LLM call]                                      │
│     │                                                │
│     ├── Success → reset failure count                │
│     │                                                │
│     └── Failure → increment count                    │
│            │                                         │
│            ├── count < 5 → retry with backoff        │
│            │                                         │
│            └── count >= 5 → OPEN circuit             │
│                   │                                  │
│  State: OPEN     │                                  │
│     │            │                                  │
│     ▼            │                                  │
│  [Fast-fail all requests]                           │
│     │                                                │
│     └── After 60s → HALF-OPEN                       │
│            │                                         │
│  State: HALF-OPEN                                   │
│     │                                                │
│     ▼                                                │
│  [Try one request]                                  │
│     │                                                │
│     ├── Success → CLOSED                            │
│     └── Failure → OPEN again                        │
└──────────────────────────────────────────────────────┘
```

### 6.3 Fallback Chain

```
Request
   │
   ▼
┌─────────────────┐
│ Primary: GPT-4o │ ─── fail ───┐
└────────┬────────┘             │
         │ success              ▼
         ▼              ┌─────────────────┐
      [Return]          │ Fallback 1:     │ ─── fail ───┐
                        │ Claude Sonnet   │             │
                        └────────┬────────┘             │
                                 │ success              ▼
                                 ▼              ┌─────────────────┐
                              [Return]          │ Fallback 2:     │
                                                │ GPT-4o-mini     │
                                                └────────┬────────┘
                                                         │ fail
                                                         ▼
                                                ┌─────────────────┐
                                                │ Fallback 3:     │
                                                │ Local Llama 3.1 │
                                                │ (degraded mode) │
                                                └─────────────────┘
```

### 6.4 Observability Stack

```
┌────────────────────────────────────────────────────────┐
│                 THREE PILLARS                           │
├────────────────────────────────────────────────────────┤
│                                                         │
│ 1. LOGS (Structured JSON)                              │
│ ─────────────────────────                              │
│ {                                                       │
│   "timestamp": "2024-01-15T10:30:00Z",                 │
│   "level": "info",                                     │
│   "trace_id": "abc123",                                │
│   "user_id": "user_456",                               │
│   "event": "llm_call",                                 │
│   "model": "gpt-4o-mini",                              │
│   "input_tokens": 1500,                                │
│   "output_tokens": 200,                                │
│   "latency_ms": 1200,                                  │
│   "cost_usd": 0.0003                                   │
│ }                                                       │
│                                                         │
│ 2. METRICS (Prometheus)                                │
│ ────────────────────────                               │
│ • request_latency_seconds{p50, p95, p99}              │
│ • error_rate_total{model, error_type}                 │
│ • tokens_used_total{model, direction}                 │
│ • cost_usd_total{model}                               │
│ • cache_hit_rate{layer}                               │
│ • escalation_rate                                      │
│                                                         │
│ 3. TRACES (Jaeger/Datadog)                            │
│ ──────────────────────────                            │
│ request_id: abc123                                     │
│ ├─ api_gateway: 30ms                                  │
│ ├─ guardrails_input: 50ms                             │
│ ├─ rag_retrieval: 300ms                               │
│ │  ├─ embedding: 100ms                                │
│ │  └─ vector_search: 200ms                            │
│ ├─ reranking: 180ms                                   │
│ ├─ llm_generation: 1400ms                             │
│ └─ guardrails_output: 80ms                            │
└────────────────────────────────────────────────────────┘
```

#### Key Metrics & Alerts

| Metric | Target | Alert Threshold |
|--------|--------|-----------------|
| Error rate | < 1% | > 5% |
| P95 latency | < 3s | > 10s |
| Escalation rate | < 15% | > 25% |
| Cache hit rate | > 25% | < 10% |
| Cost per request | < $0.01 | > $0.05 |
| Token usage (avg) | < 2K | > 5K |

---

## 7. Cost Optimization

### 7.1 Model Cascade

```
Request
   │
   ▼
┌─────────────────────────────────────────┐
│ Cheap model: GPT-4o-mini                │
│ Cost: $0.00015/1K tokens                │
└────────────────┬────────────────────────┘
                 │
         confidence ≥ 0.85?
         /              \
       Yes               No
        │                 │
        ▼                 ▼
    [Return]     ┌─────────────────────────────────┐
                 │ Expensive model: GPT-4o         │
                 │ Cost: $0.005/1K tokens          │
                 └─────────────────────────────────┘

Result:
  80% resolved by mini:  0.80 × $0.00015 = $0.00012
  20% escalated to 4o:   0.20 × $0.005   = $0.00100
  Blended cost:                          = $0.00112/req

vs all GPT-4o:                           = $0.00500/req
Savings: 78%
```

### 7.2 Token Optimization Strategies

| Strategy | Token Reduction | Implementation |
|----------|----------------|----------------|
| Prompt compression | 30-50% | Remove examples after learning |
| Context trimming | 20-40% | Only top-3 RAG chunks |
| Output length limit | Variable | max_tokens parameter |
| Chat summarisation | 40-60% | Summarise old turns |

### 7.3 Cost Tracking

```python
# Track cost per request
def track_cost(model: str, input_tok: int, output_tok: int) -> float:
    PRICES = {
        "gpt-4o":      {"in": 0.005,   "out": 0.015},
        "gpt-4o-mini": {"in": 0.00015, "out": 0.0006},
    }
    p = PRICES.get(model, {"in": 0.001, "out": 0.002})
    cost = (input_tok * p["in"] + output_tok * p["out"]) / 1000
    
    # Log for monitoring
    log_metric("cost_usd", cost, {"model": model})
    
    return cost

# Daily budget enforcement
def check_budget(user_id: str, request_cost: float) -> bool:
    today_spend = get_user_spend_today(user_id)
    user_budget = get_user_daily_budget(user_id)
    
    if today_spend + request_cost > user_budget:
        raise BudgetExceededError(f"Daily budget ${user_budget} exceeded")
    
    return True
```

### 7.4 Cost Estimation Table

| Scale | Requests/day | Avg tokens | Model | Daily Cost | Monthly |
|-------|-------------|------------|-------|------------|---------|
| Small | 1K | 2K | mini | $0.30 | $9 |
| Medium | 10K | 2K | mini | $3 | $90 |
| Medium | 10K | 2K | cascade | $11 | $330 |
| Large | 100K | 2K | mini | $30 | $900 |
| Large | 100K | 2K | cascade | $110 | $3,300 |
| Enterprise | 1M | 2K | cascade | $1,100 | $33K |

---

## 8. Deployment

### 8.1 Cloud Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        AWS ARCHITECTURE                      │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│ CloudFront (CDN) + WAF                                       │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│ API Gateway                                                  │
│ • Rate limiting (per user/IP)                               │
│ • JWT validation                                             │
│ • Request routing                                            │
└─────────────────────────────────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
┌───────────────┐     ┌───────────────┐     ┌───────────────┐
│ ECS/Fargate   │     │ Lambda        │     │ SQS           │
│ (API servers) │     │ (webhooks,    │     │ (async jobs)  │
│               │     │  small tasks) │     │               │
└───────┬───────┘     └───────────────┘     └───────┬───────┘
        │                                           │
        │     ┌─────────────────────────────────────┘
        │     │
        ▼     ▼
┌─────────────────────────────────────────────────────────────┐
│ ECS Workers (LLM processing)                                 │
│ • Auto-scaling: CPU > 70% → scale up                        │
│ • Min: 2, Max: 20                                           │
└─────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│                     DATA STORES                              │
│                                                              │
│ ┌──────────────┐ ┌──────────────┐ ┌──────────────┐         │
│ │ ElastiCache  │ │ RDS/Aurora   │ │ S3           │         │
│ │ (Redis)      │ │ (PostgreSQL) │ │ (Documents)  │         │
│ │ Sessions,    │ │ Users,       │ │ Files,       │         │
│ │ Cache        │ │ History      │ │ Logs         │         │
│ └──────────────┘ └──────────────┘ └──────────────┘         │
│                                                              │
│ ┌──────────────────────────────────────────────────┐        │
│ │ Pinecone (managed) or OpenSearch (self-hosted)   │        │
│ │ Vector embeddings                                 │        │
│ └──────────────────────────────────────────────────┘        │
└─────────────────────────────────────────────────────────────┘
```

### 8.2 CI/CD Pipeline

```
┌─────────────────────────────────────────────────────────────┐
│                    CI/CD FOR AI SYSTEMS                      │
└─────────────────────────────────────────────────────────────┘

Code Push (GitHub)
      │
      ▼
┌─────────────────────────────────────────────────────────────┐
│ 1. LINT & UNIT TESTS                                         │
│ ────────────────────                                        │
│ • Code style (ruff, black)                                  │
│ • Unit tests (mocked LLM)                                   │
│ • Type checking (mypy)                                      │
└─────┬───────────────────────────────────────────────────────┘
      │ Pass
      ▼
┌─────────────────────────────────────────────────────────────┐
│ 2. INTEGRATION TESTS                                         │
│ ────────────────────                                        │
│ • RAG pipeline tests (sample queries)                       │
│ • Tool execution tests (sandboxed)                          │
│ • API contract tests                                        │
└─────┬───────────────────────────────────────────────────────┘
      │ Pass
      ▼
┌─────────────────────────────────────────────────────────────┐
│ 3. EVAL SUITE (Golden Dataset)                               │
│ ──────────────────────────────                              │
│ • Run 200-500 labelled test cases                           │
│ • Compare against baseline scores                           │
│ • FAIL if: pass_rate < baseline - 5%                        │
│            latency_p95 > baseline + 20%                     │
│            cost_per_req > budget                            │
└─────┬───────────────────────────────────────────────────────┘
      │ Pass
      ▼
┌─────────────────────────────────────────────────────────────┐
│ 4. STAGING DEPLOY                                            │
│ ─────────────────                                           │
│ • Deploy to staging environment                             │
│ • Run smoke tests                                           │
│ • Manual QA (optional)                                      │
└─────┬───────────────────────────────────────────────────────┘
      │ Approve
      ▼
┌─────────────────────────────────────────────────────────────┐
│ 5. PRODUCTION DEPLOY (Blue-Green)                            │
│ ─────────────────────────────────                           │
│ • Deploy to green environment                               │
│ • Shift 1% traffic (canary)                                 │
│ • Monitor for 30 min                                        │
│ • If healthy: shift 10% → 50% → 100%                       │
│ • If issues: instant rollback to blue                       │
└─────────────────────────────────────────────────────────────┘
```

### 8.3 Prompt Versioning

```yaml
# prompts/customer_support_v2.yaml
metadata:
  name: customer_support
  version: "2.1.0"
  author: "ai-team"
  created: "2024-01-15"
  description: "Customer support system prompt"
  
  # A/B test configuration
  experiment:
    enabled: true
    traffic_split:
      v2.0.0: 50%
      v2.1.0: 50%

prompt:
  system: |
    You are a helpful customer support agent for {company_name}.
    
    Guidelines:
    - Be concise and friendly
    - Always verify order numbers before discussing orders
    - Escalate to human if: customer is upset, legal question, >$1000 refund
    
    Available tools: {tools_list}
  
  few_shot_examples:
    - user: "Where's my order?"
      assistant: "I'd be happy to help track your order. Could you provide your order number?"

metrics:
  baseline:
    csat: 4.2
    resolution_rate: 0.72
    avg_turns: 3.5
```

---

## 9. Example Use Case: Enterprise AI Assistant

### 9.1 Requirements

```
FUNCTIONAL:
• Answer questions about company policies, products, procedures
• Search internal knowledge base (Confluence, SharePoint, Slack)
• Execute simple tasks (schedule meeting, file ticket, lookup order)
• Support 500 concurrent users
• P95 latency < 3s

NON-FUNCTIONAL:
• PII protection (GDPR compliance)
• Audit logging for all actions
• 99.9% uptime SLA
• Cost < $5,000/month
```

### 9.2 Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                ENTERPRISE AI ASSISTANT                       │
└─────────────────────────────────────────────────────────────┘

                        ┌──────────────┐
                        │ Slack / Web  │
                        │    Client    │
                        └──────┬───────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│                      API LAYER                               │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐         │
│  │ Auth (SSO)  │  │ Rate Limit  │  │ PII Filter  │         │
│  └─────────────┘  └─────────────┘  └─────────────┘         │
└─────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│                   ORCHESTRATOR                               │
│                                                              │
│  ┌─────────────────────────────────────────────────────┐   │
│  │               INTENT CLASSIFIER                      │   │
│  │  ┌──────────┐ ┌──────────┐ ┌──────────┐            │   │
│  │  │ Q&A      │ │ Task     │ │ Chitchat │            │   │
│  │  │ (70%)    │ │ (25%)    │ │ (5%)     │            │   │
│  │  └────┬─────┘ └────┬─────┘ └────┬─────┘            │   │
│  └───────┼────────────┼────────────┼────────────────────┘   │
│          │            │            │                        │
│          ▼            ▼            ▼                        │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐        │
│  │ RAG AGENT    │ │ TASK AGENT   │ │ CHAT AGENT   │        │
│  │              │ │              │ │              │        │
│  │ • Retrieval  │ │ • Calendar   │ │ • Small talk │        │
│  │ • Rerank     │ │ • Ticketing  │ │ • Redirect   │        │
│  │ • Generate   │ │ • Order API  │ │              │        │
│  └──────────────┘ └──────────────┘ └──────────────┘        │
└─────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│                    DATA LAYER                                │
│                                                              │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐        │
│  │ Pinecone     │ │ Redis        │ │ PostgreSQL   │        │
│  │ 500K docs    │ │ Sessions     │ │ Audit logs   │        │
│  │ 2.5M chunks  │ │ Cache        │ │ User prefs   │        │
│  └──────────────┘ └──────────────┘ └──────────────┘        │
└─────────────────────────────────────────────────────────────┘
```

### 9.3 Cost Breakdown

```
MONTHLY COST ESTIMATE (500 users, 20 queries/user/day)

Requests: 500 × 20 × 30 = 300,000/month

LLM Costs:
  Intent classifier:  300K × 200 tok × $0.00015/1K  =    $9
  RAG generation:     210K × 2500 tok × $0.00015   =   $79  (70% Q&A)
  Task agent:         75K × 3000 tok × $0.0006     =  $135  (25% tasks)
  Subtotal LLM:                                      $223

Embedding Costs:
  Queries: 300K × 500 tok × $0.00002/1K            =    $3
  Ingestion: 100K chunks/month × 500 × $0.00002   =    $1
  Subtotal Embeddings:                               $4

Infrastructure:
  Pinecone (p1.x1):                                 $70
  Redis (ElastiCache):                              $50
  ECS Fargate (2 tasks):                           $150
  RDS PostgreSQL:                                   $50
  Subtotal Infra:                                  $320

──────────────────────────────────────────────────────────────
TOTAL:                                             $547/month
──────────────────────────────────────────────────────────────

Well under $5,000 budget with room for 10x growth.
```

### 9.4 Key Design Decisions

| Decision | Choice | Why |
|----------|--------|-----|
| LLM | GPT-4o-mini (default), GPT-4o (complex) | Cost + quality balance |
| Vector DB | Pinecone | Managed, scales easily |
| Retrieval | Hybrid (dense + BM25) | Better for product IDs |
| Chunking | Hierarchical (128+512) | Precise search + full context |
| Session | Redis (1h TTL) | Fast, auto-expire |
| Agents | Single orchestrator + specialists | Clear separation |

### 9.5 Monitoring Dashboard

```
┌─────────────────────────────────────────────────────────────┐
│              ENTERPRISE ASSISTANT DASHBOARD                  │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  HEALTH                          TODAY'S USAGE               │
│  ──────                          ────────────               │
│  Status: ✅ Healthy              Requests: 8,234            │
│  Uptime: 99.97%                  Users: 342                 │
│  P95 Latency: 2.1s               Cost: $18.42               │
│                                                              │
│  ERROR RATE (24h)                INTENT BREAKDOWN            │
│  ────────────────                ────────────────            │
│    │                             Q&A:      68%              │
│  5%├────────────────             Tasks:    27%              │
│    │                             Chat:      5%              │
│  0%├─────────────────────                                   │
│    0:00  6:00  12:00  18:00                                 │
│                                                              │
│  TOP QUERIES (unresolved)        ESCALATION RATE            │
│  ────────────────────────        ────────────────           │
│  1. "How do I access VPN?"       Today: 12%                 │
│  2. "Benefits enrollment date"   Target: < 15%              │
│  3. "New laptop request"         Trend: ↓ improving         │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

---

## Trade-offs Summary: Full System

| Decision | Option A | Option B | Recommendation |
|----------|----------|----------|----------------|
| Retrieval | Dense only | Hybrid | Hybrid (always) |
| Reranker | Skip | Use | Use (quality worth 200ms) |
| Cache | None | Multi-layer | Multi-layer (30%+ hit rate) |
| LLM | Single model | Cascade | Cascade (78% cost reduction) |
| Guardrails | Output only | Input + Output | Both (catch early) |
| Logging | Basic | Full observability | Full (debug production) |
| Deploy | Rolling | Blue-green | Blue-green (instant rollback) |

---

## Files in This Series

1. **PRODUCTION_ARCHITECTURE_PART1.md** — Core, GenAI, Agentic
2. **PRODUCTION_ARCHITECTURE_PART2.md** — Data, Scale, Reliability, Cost, Deploy *(this file)*
