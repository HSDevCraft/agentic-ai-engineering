# AI Agent System Design — Interview Cheat Sheet
> Print this. Have it open during mock interviews.

---

## ⏱️ 15-Minute Interview Clock

```
0:00-2:00  → CLARIFY: scale, latency, budget, privacy, reliability
2:00-5:00  → SKETCH: boxes + arrows, data flow, critical path
5:00-10:00 → DEEP DIVE: LLM choice, storage, queue, caching, guardrails
10:00-13:00→ TRADE-OFFS: name 2-3, say WHY you chose each
13:00-15:00→ FAILURE+SCALE: what breaks at 10x? metrics? monitoring?
```

---

## 🧠 LLM Selection Card

| Need | Use | Why |
|------|-----|-----|
| Best quality | GPT-4o / Claude 3.5 Sonnet | Top benchmark scores |
| Cheap + fast | GPT-4o-mini / Claude 3 Haiku | 10-30x cheaper |
| Long context | Claude 3.x (200K) | 200K > GPT-4o 128K |
| Tool calling | GPT-4o, Llama 3.1 8B | Native function calling |
| Code tasks | GPT-4o, Qwen2.5-Coder | Code-trained |
| Privacy / local | Llama 3.1 8B (Ollama) | Never leaves server |
| High throughput | vLLM + any model | 24x faster than HF |
| Embeddings | text-embedding-3-small | Cheap, good quality |
| Local embeddings | BGE-small / nomic-embed | Free, fast, private |

---

## 🗄️ Storage Selection Card

| Data | Storage | Why |
|------|---------|-----|
| Vector search | Pinecone / Qdrant / Weaviate | ANN search |
| Local/small RAG | ChromaDB | Zero setup |
| Sessions | Redis | Sub-ms, TTL support |
| Structured records | PostgreSQL | ACID, joins |
| Audit logs | S3 + Athena | Cheap, queryable |
| Conversation history | DynamoDB | Scale, TTL |
| File/doc storage | S3 / Azure Blob | Cheap, durable |

---

## 🏗️ Architecture Patterns Quick-Pick

```
Simple task, one domain     → Single ReAct Agent
Multi-step, predictable     → Plan-and-Execute
Multiple domains, parallel  → Supervisor + Workers
ETL / document pipeline     → Pipeline/Chain
High concurrency            → Async Event-Driven
High-risk actions           → Human-in-the-Loop gate
Need accuracy verification  → Debate / Self-Consistency
```

---

## 💰 Cost Formulas

```
Cost per request = (input_tokens + output_tokens) × price_per_1K ÷ 1000

Daily cost = cost_per_request × requests_per_day

Monthly budget = daily_cost × 30

Break-even (local vs cloud):
  Hardware cost ÷ ((cloud_cost - local_cost) × requests/day × 365)
```

**Quick estimates (GPT-4o-mini, avg 2K tokens/request):**
- 1K req/day  → ~$0.30/day  → ~$9/month
- 10K req/day → ~$3/day     → ~$90/month
- 100K req/day→ ~$30/day    → ~$900/month

---

## 📊 Key Metrics (memorise these)

```
GOLDEN SIGNALS:
  error_rate         < 1%      (alert > 5%)
  p95_latency        < 3s      (alert > 10s)
  throughput         req/sec
  saturation         CPU < 80%

AI-SPECIFIC:
  cost_per_request   track vs budget
  cache_hit_rate     target > 30%
  escalation_rate    target < 15%
  tool_error_rate    target < 2%
  token_per_request  watch for context bloat
  task_completion    target > 80%
```

---

## 🔒 Safety Checklist

```
□ PII masked before LLM call, restored after
□ Prompt injection detection on all user input
□ Output toxicity filter
□ Confidence threshold → human review if low
□ Tool execution sandboxed (read-only by default)
□ Irreversible actions require explicit confirmation
□ Full audit log of every agent action
□ Rate limiting per user
□ Circuit breaker on LLM provider
```

---

## ⚡ RAG Quick Reference

```
Chunk size:    512 tokens, 64 overlap (general)
Retrieval:     Hybrid (dense + BM25) → RRF merge → rerank top-5
Embedding:     text-embedding-3-small (cloud) / BGE-small (local)
Reranker:      bge-reranker-v2-m3 (adds ~200ms, big quality gain)
Vector DBs:    Pinecone (managed) | Qdrant (self-hosted) | Chroma (local)

LATENCY BUDGET (target < 3s total):
  Query rewrite:  200ms
  Retrieval:      300ms
  Reranking:      200ms
  Generation:    1500ms
  Overhead:       300ms
```

---

## 🔄 Reliability Patterns

```
Retry:          exponential backoff, max 3 attempts, jitter
Circuit breaker: open after 5 failures, try after 60s timeout
Fallback:       GPT-4o → Claude Sonnet → GPT-4o-mini → local
Timeout:        hard limit every LLM call (30s default)
Cache:          semantic cache, 20-40% hit rate typical
Queue:          async with dead-letter queue for failed jobs
```

---

## 🏆 Trade-Off Cheat Sheet

| Decision | Option A | Option B | Choose A when | Choose B when |
|----------|----------|----------|---------------|---------------|
| Model | GPT-4o | GPT-4o-mini | Quality critical | Cost sensitive |
| Memory | Vector DB | SQL | Semantic search | Exact lookup |
| Retrieval | Dense only | Hybrid | Simple, fast | Production |
| Agents | Single | Multi-agent | Simple tasks | Complex, parallel |
| Execution | Sync | Async | Simple UX | High throughput |
| LLM host | Cloud | Local | Best quality | Privacy / free |
| Chunking | Fixed | Semantic | Simple docs | Complex docs |
| Testing | Unit only | + Behavioral | Tooling only | Quality matters |

---

## 🗣️ Phrases That Impress Interviewers

- *"I'd use a model cascade here — cheap model first, escalate to GPT-4o only if confidence is low. Saves ~75% cost."*
- *"I'd put a queue between ingestion and processing so spikes don't drop requests."*
- *"We need hybrid retrieval — dense for semantic meaning, BM25 for exact product IDs."*
- *"I'd implement a circuit breaker here — if OpenAI is down, fail fast instead of queuing up timeouts."*
- *"For this use case I'd use LangGraph — it gives us checkpointing so we can resume if the agent crashes mid-task."*
- *"The key trade-off is latency vs accuracy — the reranker adds 200ms but cuts irrelevant results by 60%."*
- *"We'd need a human-in-the-loop gate before any irreversible actions — sending email, charging a card."*
- *"I'd track escalation rate as the primary quality metric — if agents can't resolve it, something's wrong."*

---

## ❌ Common Mistakes to Avoid

```
✗ "Use GPT-4 for everything" → Show model selection reasoning
✗ "Store it in a database" → Name the specific DB and why
✗ No trade-offs mentioned → Always name at least 2
✗ Ignoring failure modes → "What if the LLM is down?"
✗ No monitoring → Always mention 2-3 metrics
✗ Forgetting guardrails → Safety is a signal of senior thinking
✗ Overcomplicating → "Multi-agent" for a simple Q&A is wrong
✗ Forgetting cost → Mention token cost and optimisation
```
