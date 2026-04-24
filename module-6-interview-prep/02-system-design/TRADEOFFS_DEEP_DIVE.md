# AI Agent System Design — Trade-Offs Deep Dive

> Interviewers care most about your **reasoning**, not your answer.  
> This document gives you the vocabulary and depth to discuss every major trade-off.

---

## How to Present a Trade-Off in an Interview

**Template:**
> *"I chose [X] over [Y] because [specific reason tied to requirements].  
> The downside is [honest weakness], which I'd mitigate by [mitigation]."*

**Example:**
> *"I chose GPT-4o-mini over GPT-4o because the requirements said <5s latency and $0.10/request budget. Mini is 10x cheaper and 2x faster. The downside is lower reasoning quality, which I'd mitigate by routing complex queries (>200 words, multi-step) to GPT-4o automatically."*

---

## Trade-Off 1: Model Quality vs Cost

### The Spectrum

```
LOCAL FREE          CHEAP CLOUD         PREMIUM CLOUD
────────────────────────────────────────────────────────►
Llama 3.2 3B   GPT-4o-mini    GPT-4o    Claude 3 Opus
   $0/1K        $0.00015/1K   $0.005/1K  $0.015/1K
   Fast          Fast           Slow       Slow
   Good          Good+          Best       Best+
```

### Decision Framework

```
Task Properties → Model Choice

Simple Q&A, factual lookup        → gpt-4o-mini (good enough, cheap)
Complex reasoning, planning       → gpt-4o (worth the cost)
Multi-step agent, tool use        → gpt-4o or llama-3.1:8b
Code generation                   → gpt-4o or qwen2.5-coder
Sensitive data, privacy-critical  → local model (llama3.1:8b via Ollama)
Ultra-high volume (>1M/day)       → local model or fine-tuned small model
Long documents (>50K tokens)      → claude-3.x (200K context)
```

### The Cascade Pattern (best of both worlds)

```
Request arrives
    │
    ▼
[CHEAP MODEL]  ─── confidence ≥ 0.85? ──► Return answer  ✓
    │
    │ confidence < 0.85 OR complex signal
    ▼
[EXPENSIVE MODEL] ──────────────────────► Return answer  ✓

Result: ~80% requests resolved cheap, ~20% escalated
Net cost: 0.8 × $0.00015 + 0.2 × $0.005 = $0.00122/req
vs all-GPT4: $0.005/req  →  75% cost reduction
```

### Interview Phrasing
> *"I'd implement a model cascade. Most queries — maybe 80% — can be handled by gpt-4o-mini at $0.00015/1K tokens. Only complex or low-confidence ones escalate to GPT-4o. This cuts cost by ~75% with negligible quality loss on the simple queries."*

---

## Trade-Off 2: Single Agent vs Multi-Agent

### When Single Agent Wins

```
USE SINGLE AGENT WHEN:
✓ Task fits in one context window
✓ Sequential is fine (no parallel speedup needed)
✓ Debugging matters (single trace is simpler)
✓ Latency is critical (no orchestration overhead)
✓ Cost is constrained (multi-agent = more LLM calls)
✓ Simple domain (no specialisation benefit)
```

### When Multi-Agent Wins

```
USE MULTI-AGENT WHEN:
✓ Task naturally has independent parallel subtasks
✓ Different subtasks need different system prompts/tools
✓ Context window would overflow with all info in one place
✓ Quality improves with specialist agents
✓ Verification/debate improves accuracy
✓ Different latency SLAs per subtask
```

### Overhead Costs of Multi-Agent

```
Each agent boundary adds:
  - 1 extra LLM call (orchestration)
  - 100-500ms coordination latency
  - Complexity in error propagation
  - Harder distributed tracing
  - State serialisation between agents

Rule of thumb: only go multi-agent if benefit > 2x overhead
```

### Interview Phrasing
> *"For this design I'd start with a single agent. Multi-agent adds orchestration overhead and makes debugging harder. I'd only switch if we hit context window limits or if parallelism is needed to meet the 5-second SLA."*

---

## Trade-Off 3: Sync vs Async Execution

### Synchronous

```
User ──► Agent ──► [waits] ──► Response
         (blocking, user sees spinner)

Pros:  Simple, immediate feedback, easy error handling
Cons:  Ties up server threads, poor for long tasks, no partial results
Use:   Interactive chat, simple Q&A, < 5s tasks
```

### Asynchronous (Queue-based)

```
User ──► API ──► Queue ──► Worker ──► DB
         │                              │
         │ (immediate job ID)           │ (polls or webhook)
         ▼                              ▼
       "Job started"              "Job complete: result"

Pros:  Handles spikes, retryable, decoupled, scales independently
Cons:  Complex UX, no immediate response, polling/webhook needed
Use:   Research tasks, document processing, > 10s tasks
```

### Streaming (middle ground)

```
User ──► Agent ──► [streams tokens] ──► User sees text appearing
         (non-blocking, partial results)

Pros:  Perceived speed (first token < 500ms), no spinner
Cons:  Complex client, partial failures hard to handle
Use:   Chat interfaces, code generation, any generation task
```

### Interview Phrasing
> *"I'd use streaming for the interactive chat interface — first token in <500ms feels much faster than waiting for the full response. For the async research tasks that take 2-5 minutes, I'd use a job queue so the user gets an immediate job ID and we poll for completion."*

---

## Trade-Off 4: RAG vs Fine-Tuning vs In-Context Learning

```
                    LATENCY  COST    FRESHNESS  QUALITY  EFFORT
────────────────────────────────────────────────────────────────
In-Context          Fast     Low     Instant    Medium   Low
(few-shot examples)

RAG                 Medium   Medium  Real-time  High     Medium
(retrieval)

Fine-Tuning         Fast     High    Stale      High+    High
(trained weights)   (inference only)

Hybrid RAG+FT       Medium   High    Real-time  Highest  Highest
```

### Decision Guide

```
Use IN-CONTEXT when:
  - Small amount of examples (< 20)
  - Task is general, not domain-specific
  - Prototyping or low-traffic

Use RAG when:
  - Large private knowledge base (> 100 docs)
  - Data changes frequently
  - Need to cite sources
  - Multiple data sources

Use FINE-TUNING when:
  - Very specific output format/style required
  - High volume (amortises training cost)
  - RAG quality is insufficient
  - Latency is critical (no retrieval step)

Use HYBRID when:
  - Fine-tuned for style + RAG for facts
  - Medical/legal domains needing both accuracy + format
```

### Interview Phrasing
> *"I'd start with RAG. It's faster to implement, handles data freshness automatically, and lets us cite sources. Fine-tuning makes sense later if we need consistent output format or if the model needs domain-specific reasoning that RAG can't provide."*

---

## Trade-Off 5: Vector DB Selection

### Comparison Matrix

```
                PINECONE    WEAVIATE    QDRANT      CHROMA      PGVECTOR
─────────────────────────────────────────────────────────────────────────
Hosting         Managed     Self/Cloud  Self/Cloud  Local       Self
Setup           5 min       1 hour      30 min      5 min       30 min
Scale           Unlimited   High        High        < 1M        Medium
Filtering       Good        Excellent   Excellent   Basic       SQL
Multi-tenancy   Built-in    Built-in    Collections Manual      Schemas
GraphQL         No          Yes         No          No          No
Cost            $$          $           $           Free        Free+infra
Best For        Quick prod  Enterprise  High perf   Local dev   Existing PG
```

### Capacity Planning

```
Storage estimate:
  docs × avg_chunks × embedding_dim × 4 bytes

Example (5M docs, 5 chunks each, 1536-dim ada-002):
  5M × 5 × 1536 × 4 = 153.6 GB raw vectors
  + metadata + index overhead ≈ 200-250 GB total

Pinecone p1 pod: 1M vectors, 1GB RAM → need 25+ pods
Pinecone p2 pod: 5M vectors, 8GB RAM → need 5 pods
Cost at p2: ~$5,000/month for 5M docs
```

---

## Trade-Off 6: Chunking Strategy

### Fixed vs Semantic Chunking

```
FIXED SIZE CHUNKING:
  Simple: split every N tokens with M overlap
  Pros:  predictable, fast, easy to implement
  Cons:  splits mid-sentence, mid-concept → retrieval misses

  chunk_size = 512  # sweet spot for most content
  overlap    = 64   # ~12% overlap preserves context across boundaries

SEMANTIC CHUNKING:
  Split at paragraph/section/sentence boundaries
  Pros:  preserves meaning, better retrieval
  Cons:  variable chunk sizes, harder to predict

HIERARCHICAL (parent-child):
  Small chunks for retrieval (128-256 tokens)
  Large parent chunk passed to LLM (512-1024 tokens)
  Pros:  precise retrieval + full context for generation
  Cons:  2x storage, more complex
```

### What Chunk Size to Use

```
SHORT docs (< 5 pages):    256-512 tokens, overlap 32
LONG docs (> 20 pages):    512-1024 tokens, overlap 128
CODE:                       Function/class boundaries (variable)
LEGAL/MEDICAL:             Section boundaries (variable)
CHAT/DIALOGUE:             Turn boundaries (variable)
FAQs:                      Q+A pair = 1 chunk
```

---

## Trade-Off 7: Human-in-the-Loop Design

### Threshold Setting

```
Too permissive → agent does harmful things autonomously
Too strict     → humans bottleneck the system, latency suffers

Finding the right threshold:
  Start strict (require human for everything)
  Measure: what % of human reviews were "approved as-is"?
  Gradually raise auto-approve threshold until false positive rate acceptable
  
Target: < 5% of auto-approved actions need reversal
```

### Action Risk Matrix

```
                    REVERSIBLE          IRREVERSIBLE
                    ────────────────────────────────
LOW IMPACT          Auto-approve        Confirm once
  (search, lookup)

MEDIUM IMPACT       Auto-approve        Require confirmation
  (update record)   + audit log         + reason

HIGH IMPACT         Human review        Human review
  (send email)      within 5 min        + senior approval

CRITICAL            Always human        Always human
  (delete data)     + dual control      + legal review
```

### Interview Phrasing
> *"I'd implement a risk-tiered human-in-the-loop. Read-only actions like search are auto-approved. Updates require logging. Irreversible actions like sending emails require a human confirmation step. The confidence threshold for auto-approval is configurable so we can tighten it if we see issues."*

---

## Trade-Off 8: Guardrails Placement

### Input vs Output Guardrails

```
INPUT GUARDRAILS:                    OUTPUT GUARDRAILS:
  Before LLM call                      After LLM call
  ✓ Catch early → save tokens          ✓ Check LLM output quality
  ✓ Block injection before damage      ✓ Verify citations
  ✓ PII masking protects model         ✓ Detect hallucinations
  ✗ Can't catch LLM-generated issues   ✗ Adds latency after generation
                                       ✗ Wasted tokens if output rejected
```

### The Dual Guardrail Pattern

```
User Input
    │
    ▼
[INPUT GUARD]  ← PII mask, injection detect, content filter, length limit
    │   Reject? → Return error immediately (no LLM cost)
    ▼
[LLM CALL]
    │
    ▼
[OUTPUT GUARD] ← hallucination check, PII redact, toxicity, format validate
    │   Reject? → Retry or return safe fallback
    ▼
Response to User
```

### Latency Impact of Guardrails

```
Fast guards (add < 50ms):
  Regex-based PII detection
  Keyword blocklist
  Length check
  Format validation

Medium guards (add 50-200ms):
  ML-based toxicity classifier
  Injection detection model

Slow guards (add 200-2000ms):
  LLM-based fact checking
  External API verification
  Cross-reference against knowledge base

→ Run fast guards synchronously
→ Run slow guards async where possible (log & verify after response)
```

---

## Trade-Off 9: Stateless vs Stateful Agents

### Stateless Agents

```
Each request is independent. No memory between calls.

Pros:  Simple, infinitely scalable, easy to test
Cons:  No continuity, user must repeat context, worse UX for complex tasks

Use when:  Single-shot tasks, APIs, document analysis
```

### Stateful Agents

```
Maintain context across multiple calls (sessions).

State stored in:
  Redis   → recent conversation turns (fast, TTL)
  DB      → long-term history, user preferences
  Vector  → semantic memory (search by meaning)

Pros:  Better UX, can reference previous messages, learn preferences
Cons:  Complex scaling, state synchronisation, storage cost

Use when:  Chat assistants, personal agents, workflow systems
```

### Session State Architecture

```
Request arrives with session_id
    │
    ▼
Load state from Redis (recent turns, summary, user prefs)
    │
    ▼
[AGENT RUNS]
    │
    ▼
Save updated state to Redis (TTL 1 hour)
Async: save full history to PostgreSQL
Async: update vector memory if significant new info
```

---

## Trade-Off 10: Build vs Buy (Frameworks)

```
FRAMEWORK      BUILD TIME  FLEXIBILITY  DEBUGGING  LOCK-IN
──────────────────────────────────────────────────────────
From scratch   High        Full         Easy        None
LangChain      Low         High         Medium      Low
LangGraph      Low         High         Good        Low
CrewAI         Low         Medium       Hard        Medium
AutoGen        Low         Medium       Hard        Medium
SmolAgents     Low         Medium       Good        Low

Rule:
  Prototype → any framework (speed matters)
  Production → LangGraph (stateful) or custom (full control)
  
Red flags with frameworks:
  "Magic" that hides what the LLM is actually doing
  Difficult to add custom error handling
  No streaming support
  Poor observability hooks
```

---

## Frequently Asked Follow-Up Questions

### "How would you reduce latency by 50%?"

```
1. Stream responses (perceived latency improvement, first token < 500ms)
2. Pre-compute common queries (cache hit rate 30-40%)
3. Parallel tool execution (3 tools in parallel = same as 1 sequential)
4. Smaller model for classification/routing steps
5. Reduce context window (trim history, compress memory)
6. Regional deployment (co-locate with users)
```

### "How would you handle 10x traffic spike?"

```
1. Queue absorbs spike (SQS/Redis queue with worker pool)
2. Auto-scale workers based on queue depth
3. Circuit breaker prevents cascading failures
4. Rate limiting per user prevents abuse
5. Cache serves repeated queries without LLM calls
6. Priority queue: paid users first, free users shed load
```

### "What if the LLM provider goes down?"

```
1. Circuit breaker detects failure (5 failures → open circuit)
2. Fallback chain: GPT-4o → Claude → GPT-4o-mini → local Ollama
3. Queue requests during outage, replay when recovered
4. Graceful degradation: return cached/simplified response
5. Alert on-call engineer via PagerDuty
6. Status page update for users
```

### "How do you prevent hallucinations?"

```
1. RAG with citation requirement (most effective)
2. Confidence threshold + human review below threshold
3. Self-consistency: run 3x, check agreement
4. Fact verification tool: check claims against knowledge base
5. Output schema enforcement (JSON schema validation)
6. Restrict domain (narrow system prompt reduces hallucination scope)
7. Post-processing: LLM-as-judge verifies factual claims
```

### "How do you evaluate quality over time?"

```
1. Golden dataset: 200-500 labelled examples, run on every deploy
2. LLM-as-judge: automated scoring on sample of live traffic
3. Human review: 1% of responses reviewed by team weekly
4. User feedback: thumbs up/down, escalation rate
5. Regression alerts: pass rate drops > 5% → block deploy
6. A/B testing: compare new model/prompt vs current on real traffic
```

---

## Scoring Rubric (From an Interviewer's Perspective)

| Dimension | Junior (3/5) | Mid (4/5) | Senior (5/5) |
|-----------|--------------|-----------|--------------|
| **Requirements** | Jumps to design | Asks 2-3 questions | Systematically clarifies all axes |
| **Architecture** | Correct boxes | Correct + explains choices | Correct + alternatives considered |
| **LLM selection** | "Use GPT-4" | Picks appropriate model | Cascade strategy, cost estimate |
| **Trade-offs** | Mentions 1 | Names 2-3 clearly | Quantifies trade-offs |
| **Failure modes** | Doesn't mention | "What if LLM is down?" | Full failure tree |
| **Cost** | Not mentioned | Rough estimate | Per-request breakdown |
| **Monitoring** | Not mentioned | Names 2 metrics | Golden signals + AI-specific |
| **Testing** | "I'd write tests" | Unit + integration | Full pyramid + adversarial |

---

## The 3 Questions That Separate Senior from Mid

1. **"What's your cost estimate per request and per day at target scale?"**  
   → Shows you think about business impact, not just tech

2. **"How would you detect when the agent is silently underperforming?"**  
   → Shows operational maturity, monitoring depth

3. **"What would cause this system to fail in a way that's hard to detect?"**  
   → Shows adversarial thinking, reliability engineering mindset
