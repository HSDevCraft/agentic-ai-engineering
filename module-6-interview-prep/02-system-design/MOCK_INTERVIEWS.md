# Mock Interview Practice Sessions
> Simulate real interviews. Time yourself. Score your answers with the rubric.

---

## How to Use

1. Cover the **"Strong Answer"** section
2. Set a **15-minute timer**
3. Answer out loud (or write in a doc)
4. Uncover the strong answer and compare
5. Score yourself 1-5 on each dimension
6. Repeat until you consistently score 4+

---

## Mock Interview 1 — Customer Support Agent (Entry Level)

**Interviewer:** "Design an AI customer support agent for an e-commerce company that handles 5,000 tickets per day via live chat. Responses should feel immediate."

### Clarifying Questions You Should Ask
```
→ What's "immediate"? (target < 2s? streaming OK?)
→ What topics? (returns, orders, product questions, billing?)
→ When should it escalate to humans?
→ Do we have an existing knowledge base?
→ Any privacy requirements (credit card numbers in chat)?
→ One language or multilingual?
```

### Strong Answer (reveal after timer)

**Architecture:**
```
Chat widget → API Gateway → Redis Queue → Agent Worker Pool

Worker pipeline:
1. PII Detection + Masking  (regex, < 20ms)
2. Intent Classifier         (gpt-4o-mini, ~200ms)
3. Route:
   - Simple FAQ      → RAG Agent (local Llama 3.1 8B + KB)
   - Order status    → Order API lookup + template response
   - Billing         → Billing Specialist Agent
   - Complaint/edge  → Human queue (< 15% target)
4. Guardrails check          (toxicity, PII in output)
5. Stream response to user
```

**LLM Choices:**
- Classifier: gpt-4o-mini (cheap, fast, good enough for category detection)
- FAQ Agent: local Llama 3.1 8B (privacy for order data, zero marginal cost)
- Billing Agent: gpt-4o-mini (needs reliable tool calling)

**Trade-offs I'm making:**
1. Local LLM for FAQ: privacy + free, but worse quality than GPT-4o
2. Streaming: perceived speed (first token < 500ms) but complex client
3. Queue: handles spikes, but adds 50-100ms latency vs sync

**Monitoring:**
- CSAT score per agent type
- Escalation rate (alert if > 20%)
- P95 latency (alert if > 3s)
- Auto-resolution rate (target > 70%)

**Cost estimate:**
- 5K tickets/day × avg 1K tokens × $0.00015/1K = $0.75/day

### Score Rubric

| Dimension | Your Score (1-5) | Notes |
|-----------|-----------------|-------|
| Clarified requirements | | |
| Correct architecture | | |
| Named specific models | | |
| 2+ trade-offs | | |
| Mentioned failure modes | | |
| Cost estimate | | |
| Monitoring plan | | |

---

## Mock Interview 2 — RAG System at Scale (Mid-Level)

**Interviewer:** "Your company has 2 million internal documents across Confluence, SharePoint, and Slack. Employees ask questions in natural language. Design the system. 500 concurrent users. P95 latency < 3s."

### Clarifying Questions You Should Ask
```
→ Document types? (plain text, PDFs, code, images?)
→ Update frequency? (how often do docs change?)
→ Access control? (can all employees see all docs?)
→ Languages? (English only or multilingual?)
→ Answer quality expectation? (citations required?)
→ Integration point? (Slack bot? Web UI? API?)
```

### Strong Answer

**Ingestion Pipeline:**
```
Data Sources (Confluence/SharePoint/Slack)
  → Connectors (webhooks + nightly full sync)
  → Parser (pypdf, html2text, slack export)
  → Chunker (512 tokens, 64 overlap, semantic split)
  → Embedder (text-embedding-3-small, batch 100)
  → Vector DB (Pinecone, metadata: source, author, date, access_groups)
```

**Query Pipeline:**
```
User query
  → Query Rewriter (gpt-4o-mini): expand, fix spelling, add synonyms
  → Hybrid Retrieval: dense (Pinecone) + BM25 sparse → RRF merge, top-20
  → Access Filter: WHERE metadata.access_groups INTERSECTS user.groups
  → Reranker (bge-reranker-v2): top-5
  → Generator (gpt-4o-mini): answer with citations
  → Response + [Source 1], [Source 2], [Source 3]
```

**Key Design Decisions:**
1. **Hybrid retrieval** not just dense — product IDs, exact names need BM25
2. **Access control via metadata filter** — never expose docs pre-filter
3. **Reranker** — vector similarity ≠ relevance; adds 200ms but worth it
4. **Query rewriting** — "how do i cancel" → "subscription cancellation process" → 40% better recall

**Freshness:**
- Confluence webhook on page update → re-chunk + re-embed changed doc only
- Hash comparison: skip re-embedding if content unchanged
- Target: < 30 min from edit to searchable

**Scale:**
- 2M docs × 5 chunks × 1536 dim × 4 bytes = ~60 GB raw vectors
- Pinecone p2: 5M vectors/pod → 2 pods + 1 redundancy = 3 pods
- Cost: ~$1,200/month Pinecone + ~$500/month OpenAI = ~$1,700/month

**Latency budget (target < 3s):**
```
Query rewrite:     200ms
Hybrid retrieval:  350ms
Reranking:         200ms
Generation:       1,400ms (streaming)
Overhead:          300ms
Total:            2,450ms ✓
```

**Failure modes:**
- Retrieval miss → hybrid retrieval reduces this significantly
- Stale data → webhook + hash-based delta updates
- Context dilution → reranker filters to top-5 most relevant only

---

## Mock Interview 3 — Autonomous Research Agent (Senior Level)

**Interviewer:** "Design a system where a user gives a topic, and the agent independently researches it from multiple sources and produces a 2-page report. The user wants high factual accuracy. Budget is $0.50/report max."

### Clarifying Questions You Should Ask
```
→ Sources available? (web search, academic, internal docs?)
→ "High accuracy" — citations required? Fact verification?
→ Report format? (markdown, PDF, specific structure?)
→ How long can it take? (minutes? hours?)
→ Should it handle follow-up questions on the report?
→ Volume? (reports per day?)
```

### Strong Answer

**Architecture (LangGraph state machine):**
```
START
  │
  ▼
[ORCHESTRATOR]
  • Decompose topic into 4-6 sub-questions
  • Assign to parallel search agents
  │
  ▼ fan-out (parallel)
  ├─ [WEB AGENT]      → Tavily/SerpAPI (3 sources)
  ├─ [ACADEMIC AGENT] → arXiv/Semantic Scholar (3 papers)
  └─ [NEWS AGENT]     → NewsAPI (last 7 days, 3 articles)
  │
  ▼ fan-in
[FACT VERIFIER]
  • Cross-reference: claims appearing in 2+ sources = verified
  • Flag contradictions between sources
  • Score credibility per source (domain authority, date, citations)
  │
  ▼
[WRITER]
  • Structure: executive summary, 3-4 sections, conclusion
  • Inline citations [Source 1], [Source 2]
  • gpt-4o for quality (this is the final output users see)
  │
  ▼
[QUALITY GATE]
  • Check: all sub-questions answered?
  • Check: citation count > 5?
  • Pass → done | Fail → back to search (max 2 retries)
  │
  ▼
END
```

**Cost breakdown (target ≤ $0.50):**
```
Orchestrator:       1,500 tokens × $0.005/1K  = $0.008
3 search agents:    3 × 2,000 tokens × $0.00015 = $0.001
Fact verifier:      3,000 tokens × $0.005      = $0.015
Writer (gpt-4o):    8,000 tokens × $0.005      = $0.040
Quality gate:       1,000 tokens × $0.00015    = $0.0002
                                    Total:      = $0.064 ✓ (well under $0.50)
```

**Why LangGraph?**
- State checkpointing: if agent crashes at step 3, resume from step 3 (not step 1)
- Conditional edges: quality gate can loop back to search
- Built-in streaming for long-running tasks

**Accuracy mechanisms:**
1. Multi-source: contradictions surfaced before writer
2. Citations required: writer must cite specific sources
3. Fact verifier: claims in only 1 source marked as "unverified"
4. Self-consistency: quality gate checks factual coherence

**Trade-off:**
- gpt-4o for writer only (expensive but visible to user → worth it)
- gpt-4o-mini for orchestrator/verifier (unseen reasoning → cheaper OK)

---

## Mock Interview 4 — Evaluation & Monitoring (Senior/Staff Level)

**Interviewer:** "Your customer support agent has been live for 3 months. Usage is 10,000 conversations/day. How do you know if it's working well? How do you detect degradation? How do you safely roll out a new model?"

*(This is a system design + operations question. No whiteboard needed.)*

### Strong Answer

**How I know if it's working — the metric pyramid:**
```
Level 1: Business metrics (weekly)
  • CSAT score: target > 4.2/5.0
  • Ticket deflection rate: target > 70% (no human needed)
  • Revenue impact: support cost per conversation

Level 2: Quality metrics (daily)  
  • Human escalation rate: target < 15%
  • Callback/complaint rate: proxies for bad AI responses
  • LLM-as-judge score: sample 1% of conversations, judge scores 0-1

Level 3: Technical metrics (real-time)
  • P95 latency: alert > 5s
  • Error rate: alert > 2%
  • Token usage: alert if context > 90% of window
  • Cache hit rate: target > 25%
```

**Detecting degradation:**

*Silent degradation is the hardest problem* — the agent responds but gives wrong answers.

```
Detection strategy:
1. Golden dataset regression: 300 labelled Q&A pairs
   Run nightly → alert if pass rate drops > 5%
   
2. Embedding drift: monitor distribution of query embeddings
   Cluster shift = new query types agent wasn't trained on
   
3. Human review sampling: random 1% reviewed by team weekly
   Track "agent was wrong" rate over time
   
4. Escalation signal: sudden spike in escalation rate
   Often first sign of model degradation
   
5. User feedback: thumbs up/down → track rolling average
```

**Safe model rollout (Blue-Green):**
```
Week 1:  Deploy new model to 1% of traffic (canary)
         Compare: CSAT, escalation rate, latency, error rate
         Threshold: abort if any metric degrades > 1%
         
Week 2:  5% traffic if canary healthy
Week 3:  25% traffic
Week 4:  100% traffic

Rollback trigger:
  • CSAT drops > 0.2 points
  • Escalation rate increases > 3%
  • Error rate increases > 0.5%
  • Any production incident traced to new model

Rollback time: < 5 minutes (just shift traffic weights)
```

**What "healthy" looks like in Grafana:**
```
Dashboard panels:
  • CSAT score (7-day rolling)
  • Escalation rate (24h)
  • P95 / P99 latency (1h)
  • Error rate by error type
  • LLM-as-judge score (24h rolling)
  • Token usage trend
  • Cost per conversation
```

---

## Mock Interview 5 — System Failure Scenario (Stress Test)

**Interviewer:** "It's 3am. Your AI agent is serving 500 requests/minute. OpenAI goes down. Walk me through exactly what happens and what you'd do."

*(No diagram needed. This tests operational thinking.)*

### Strong Answer

**What the system does automatically (designed in advance):**

```
T+0:00  OpenAI API returns 503
T+0:01  First request fails → retry with jitter (attempt 1)
T+0:03  Second retry fails
T+0:05  Third retry fails
T+0:05  Circuit breaker: 5 failures in 10s → OPEN state
T+0:05  All new requests fast-fail immediately (no more 30s timeouts)
T+0:05  Fallback chain: try Claude Sonnet
T+0:05  Claude handles requests → alert fires: "Primary LLM degraded"
T+0:06  PagerDuty pages on-call engineer
T+0:07  Status page auto-updates: "Degraded performance, using backup"
```

**What the on-call engineer does:**

```
T+0:10  Acknowledge alert, check OpenAI status page (incidents.openai.com)
T+0:12  Confirm Claude fallback is working → monitor error rate + latency
T+0:15  If Claude also fails → switch to local Llama (pre-deployed in K8s)
         Quality degrades but service stays up
T+0:20  Update status page with ETA
T+1:00  OpenAI recovers → circuit breaker → HALF_OPEN
T+1:02  Test request succeeds → circuit CLOSED
T+1:03  Traffic returns to OpenAI automatically
T+2:00  Post-incident: how long did each fallback serve? quality impact?
```

**What I'd have built differently if I hadn't:**
- Health checks that detect degraded (slow) OpenAI, not just down
- Request queue during outage so no conversations are dropped
- Shadow traffic to Claude always (warm it up) so failover is instant
- Runbook tested quarterly: does the fallback actually work?

---

## Quick Self-Assessment After Each Mock

Rate 1-5 for each:
```
[ ] Did I ask clarifying questions before drawing?
[ ] Did I draw a data flow (not just a box list)?
[ ] Did I name specific technologies (Pinecone, not "vector DB")?
[ ] Did I explain WHY I chose each component?
[ ] Did I mention at least 2 explicit trade-offs?
[ ] Did I address at least 1 failure mode?
[ ] Did I give a rough cost estimate?
[ ] Did I mention monitoring/metrics?
[ ] Did I stay within 15 minutes?
[ ] Did I speak confidently without long pauses?
```

**Score 8-10: Strong hire | 5-7: Revise weak areas | < 5: More study needed**

---

## Common Interview Failure Patterns

| Pattern | What Happens | Fix |
|---------|-------------|-----|
| **Jumping to design** | Skip requirements → wrong design | Always ask 3-5 clarifying questions first |
| **"Use GPT-4 for everything"** | No model selection reasoning | Use model cascade, explain each choice |
| **No trade-offs** | Sounds junior, no depth | Proactively say "I chose X over Y because…" |
| **Vague storage** | "Store it in a database" | Name DB type, explain why (Pinecone/Redis/PG) |
| **Ignoring failure** | Interviewer asks and you fumble | Pre-empt with "The main failure mode here is…" |
| **No monitoring** | Operational blindness | Always name 2+ metrics and alert thresholds |
| **Overengineering** | Multi-agent for a simple Q&A | Match complexity to requirements |
| **Underengineering** | Single agent for a complex research task | Think about parallel execution, quality gates |
