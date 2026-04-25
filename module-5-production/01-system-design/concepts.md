# System Design Patterns for Production AI Agents

## Why Architecture Matters

A working prototype and a production system are architecturally different. A prototype handles one request at a time, runs on your laptop, has no error handling, and costs you money only when you run it. A production system handles thousands of concurrent requests, runs on distributed infrastructure, must handle every failure gracefully, and must cost predictably per request.

```
PROTOTYPE:                        PRODUCTION:
──────────────────────────        ──────────────────────────────────────────
1 request at a time           →   1,000+ concurrent requests
Localhost                     →   Distributed, multi-region
No retries                    →   Circuit breakers, fallback chains
No monitoring                 →   Full observability stack
No caching                    →   Multi-layer cache (30-40% hit rate)
Direct LLM calls              →   Model cascade, rate limiting, cost control
No auth                       →   JWT, per-user quotas, audit logs
Manual deployment             →   CI/CD with eval gates, blue-green deploy
```

---

## 1. The Seven Patterns

### Pattern 1: Single Agent with Tools

The simplest production pattern. One agent, multiple tools.

```
User Request
     │
     ▼
┌─────────────────────────────────────────────┐
│                AGENT CORE                    │
│  System Prompt + Tool Definitions           │
│                                              │
│  ┌───────────────────────────────────────┐  │
│  │          AGENT LOOP                   │  │
│  │  1. LLM decides action               │  │
│  │  2. Execute tool (or finish)         │  │
│  │  3. Update messages                  │  │
│  │  4. Repeat until done               │  │
│  └───────────────────────────────────────┘  │
└─────────────────────────────────────────────┘
     │
     ▼
┌──────┐ ┌──────┐ ┌──────┐ ┌──────┐
│Tool A│ │Tool B│ │Tool C│ │Tool D│
└──────┘ └──────┘ └──────┘ └──────┘

Best for: Tasks where one expert handles everything
Examples: Customer support bot, coding assistant, research assistant
Limit: ~15 tools (more = poor tool selection by LLM)
```

### Pattern 2: Supervisor-Worker

Manager breaks down tasks, delegates to specialised workers.

```
                ┌──────────────┐
                │  SUPERVISOR  │
                │              │
                │ Plans, routes│
                │ synthesises  │
                └──────┬───────┘
         ┌─────────────┼─────────────┐
         ▼             ▼             ▼
  ┌──────────┐  ┌──────────┐  ┌──────────┐
  │RESEARCHER│  │ ANALYST  │  │  WRITER  │
  │web_search│  │sql_query │  │ doc_edit │
  │arxiv     │  │visualise │  │ format   │
  └──────────┘  └──────────┘  └──────────┘

Best for: Tasks requiring different expertise domains
Examples: Report generation, competitive analysis, due diligence
Trade-off: Supervision overhead adds 1-2 LLM calls
```

### Pattern 3: Pipeline

Sequential chain where each agent's output is the next agent's input.

```
Raw Input
   │
   ▼
┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐
│ EXTRACT │───►│VALIDATE │───►│ ENRICH  │───►│ FORMAT  │
│         │    │         │    │         │    │         │
│ Parse   │    │ Check   │    │ Add     │    │ Output  │
│ data    │    │ quality │    │ context │    │ report  │
└─────────┘    └─────────┘    └─────────┘    └─────────┘

Best for: Data transformation, document processing, ETL
Trade-off: Sequential = one slow step blocks all subsequent steps
```

### Pattern 4: Fan-out / Fan-in

Parallel execution of independent subtasks, then aggregation.

```
          ┌──────────────────────────────┐
          │        ORCHESTRATOR          │
          └────┬─────────┬──────────┬────┘
               │         │          │
               ▼         ▼          ▼
         ┌──────────┐ ┌──────┐ ┌──────────┐
         │ TASK A   │ │TASK B│ │ TASK C   │
         │(parallel)│ │(par.)│ │(parallel)│
         └─────┬────┘ └──┬───┘ └────┬─────┘
               └─────────┼──────────┘
                         ▼
                ┌────────────────┐
                │  AGGREGATOR    │
                │  Merge results │
                └────────────────┘

Best for: Research across multiple sources, batch processing
Speedup: N× faster vs sequential (for N independent tasks)
```

### Pattern 5: Router

Single entry point that routes to specialised agents based on request type.

```
User Request
     │
     ▼
┌───────────────┐
│    ROUTER     │ Classifies intent
│ (cheap model) │
└───────┬───────┘
        │
   ┌────┼────────────┐
   ▼    ▼            ▼
 Q&A  CODING      ANALYSIS
Agent  Agent       Agent
   │    │            │
   └────┴────────────┘
              │
              ▼
           Response

Best for: Multi-purpose assistants with domain specialists
Trade-off: Classification cost (cheap model), routing errors
```

### Pattern 6: Async / Event-Driven

Long-running tasks are processed asynchronously via a queue.

```
User Request
     │
     ▼
┌──────────┐
│ API      │ Returns job_id immediately
│ Gateway  │ → HTTP 202 Accepted
└────┬─────┘
     │
     ▼
┌──────────┐
│  QUEUE   │ SQS, RabbitMQ, Celery
└────┬─────┘
     │
     ▼
┌──────────┐
│  WORKER  │ Processes when capacity available
│  POOL    │ Scales independently
└────┬─────┘
     │
     ▼
┌──────────┐
│  RESULT  │ Redis cache or DB
│  STORE   │
└────┬─────┘
     │
     ▼
User Polls: GET /jobs/{job_id}
Or Push:    Webhook / WebSocket

Best for: Tasks > 5 seconds, batch processing, document generation
Trade-off: Complexity, eventual (not instant) responses
```

### Pattern 7: Human-in-the-Loop

Agent pauses at critical decision points for human approval.

```
Agent running task
     │
     ▼ [PAUSE POINT: requires human approval]
┌────────────────────────────────────┐
│  APPROVAL GATE                     │
│                                    │
│  Action: DELETE 500 customer rows  │
│  Risk: HIGH                        │
│  Estimated cost: irreversible      │
│                                    │
│  [Approve]    [Reject]    [Modify] │
└────────────────────────────────────┘
     │ (human responds)
     ▼
Agent continues or aborts

Best for: High-stakes actions, compliance requirements, financial actions
Trade-off: Latency (humans may take minutes/hours to respond)
```

---

## 2. When to Use Which Pattern

| Task Type | Best Pattern | Why |
|---|---|---|
| Simple Q&A, chat | Single Agent | Overhead not justified |
| Customer support | Router → Single Agent | Different query types |
| Research report | Supervisor-Worker | Multiple expertise areas |
| Data pipeline | Pipeline | Sequential transformation |
| Competitive analysis | Fan-out/Fan-in | Research N competitors in parallel |
| Long document generation | Async + Pipeline | Takes >30 seconds |
| High-stakes actions | HITL gates | Irreversible consequences |

---

## 3. Infrastructure Patterns

### Request Path Design

```
Every request follows one of three paths:

SYNC PATH (< 5 seconds):
  Client → API Gateway → Agent → Response
  For: Simple Q&A, short generation

ASYNC PATH (5s - hours):
  Client → API → Queue → Worker → Result Store
  Client polls: GET /jobs/{id}
  For: Research, long documents, batch

STREAM PATH (real-time):
  Client → API → Agent → SSE/WebSocket stream
  Client receives token-by-token
  For: Chat interfaces, copilots
```

### Scaling Decision Points

```
WHEN TO SCALE:
  CPU > 70% for 5+ minutes → scale out (add workers)
  P95 latency > SLA → scale out or optimize
  Queue depth > 100 → scale out workers
  Error rate > 5% → investigate before scaling

WHAT TO SCALE:
  API servers → horizontal (stateless, add instances)
  Workers → horizontal (add worker processes)
  Vector DB → vertical (more RAM for index)
  Cache → horizontal (Redis Cluster)
  LLM → can't scale (external API) → use model cascade
```

---

## 4. The Monolith vs Microservices Decision

```
START HERE: Monolith
  + Simple deployment (single service)
  + Easy debugging (single process)
  + Low latency (no network hops)
  + Fast development

EXTRACT SERVICES WHEN:
  Component needs independent scaling → extract as service
  Different teams own different components → extract
  Component has different SLA requirements → extract
  Component needs different tech stack → extract

TYPICAL EVOLUTION:
  Monolith → separate Vector DB → separate Worker Queue → 
  → separate Guardrails Service → separate Model Router

NEVER MICROSERVICES FROM DAY ONE:
  Adds 50-100ms latency per hop
  Requires service discovery, load balancing, distributed tracing
  Team overhead scales with service count
```

---

## 5. Interview Questions

**Q: Walk me through designing a production RAG system for 10,000 users.**
A: Start with the read path: API gateway (auth, rate limiting) → input guardrails → query embedding → hybrid retrieval (dense + BM25) → reranking → LLM generation → output guardrails. Add caching at multiple layers (exact, semantic, RAG cache). Use async path for complex queries. Scale workers independently from API servers. Monitor: cost/req, P95 latency, cache hit rate, response quality. Start monolith, extract vector service when it needs dedicated resources.

**Q: When would you use the async pattern over sync?**
A: When the response takes > 5 seconds (user experience degrades with waiting), when requests need to be queued (rate limiting the LLM provider), or when tasks are batch in nature (process 1,000 documents overnight). The threshold is ~5 seconds: below that, sync is fine; above that, return a job ID immediately and let the user poll or receive a webhook.

**Q: How does a model cascade work and what savings does it provide?**
A: Route requests to the cheapest model first. If confidence is high (>80%), return that response. If low, escalate to a more capable model. In practice, 70-80% of requests can be handled by a cheap model (gpt-4o-mini at $0.15/1M tokens) vs the expensive one (gpt-4o at $5/1M tokens). Blended cost savings: 75-80%. The key is measuring confidence correctly — use the model's own assessment or a fast classifier.
