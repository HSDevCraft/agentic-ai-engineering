# Memory Systems in AI Agents

## Why Memory is a Distinct Problem

LLMs have no native memory. Every API call starts with a blank slate — the model only knows what you put in the prompt. This creates a fundamental architectural challenge:

```
WITHOUT MEMORY                    WITH MEMORY
─────────────────────            ─────────────────────────────────
User: "I'm John, I like Python"  User: "I'm John, I like Python"
Agent: "Nice to meet you John!"  Agent: "Nice to meet you John!"
                                  [stores: name=John, pref=Python]

User: "What language do I like?"  User: "What language do I like?"
Agent: "I don't know your         Agent: "You mentioned Python earlier"
        preferences"              [retrieved from memory]
```

Memory is not a single thing — it's a taxonomy of systems with different properties, trade-offs, and implementations.

---

## 1. The Four Memory Types

### 1.1 Working Memory (In-Context)

**What:** The current conversation — everything currently in the prompt.
**Capacity:** Limited by context window (4K–200K tokens depending on model)
**Duration:** Single session only — gone when the session ends
**Speed:** Instant — the model "reads" it automatically
**Cost:** Paid per token on every call

```
┌────────────────────────────────────────────────────────┐
│               CONTEXT WINDOW (128K)                     │
├────────────────────────────────────────────────────────┤
│ System Prompt                    500 tokens             │
│ Tool Definitions                1,000 tokens            │
│ RAG Context (retrieved)         3,000 tokens            │
│ Conversation History (recent)   4,000 tokens            │
│ Current User Message              200 tokens            │
│ ─────────────────────────────────────────────          │
│ AVAILABLE FOR OUTPUT            ~119,300 tokens         │
└────────────────────────────────────────────────────────┘
```

**Management strategies:**
- Rolling window: keep last N messages, discard oldest
- Summarisation: compress old turns into a short summary
- Selective: keep only messages that contain key information

---

### 1.2 Episodic Memory

**What:** Past events and interactions — "what happened when"
**Capacity:** Unlimited (stored externally in a database)
**Duration:** Persistent across sessions
**Speed:** Retrieval cost (~100-300ms)
**Use cases:** User history, past conversations, past decisions

```
Episodic memory records:
  {
    "session_id": "session_2024-01-15",
    "timestamp": "2024-01-15T10:30:00Z",
    "user_id": "user_123",
    "summary": "User asked about Python decorators, struggled with @property",
    "outcome": "Provided 3 examples, user confirmed understanding",
    "follow_up": "Check if user understood metaclasses next session"
  }
```

**Retrieval:** Find relevant past events by time range, semantic similarity, or explicit tags.

---

### 1.3 Semantic Memory

**What:** General facts, preferences, and knowledge about entities
**Capacity:** Unlimited
**Duration:** Persistent, updated over time
**Use cases:** User preferences, entity facts, learned associations

```
Semantic memory for user_123:
  {
    "name": "Alice",
    "role": "backend engineer",
    "language_preference": "Python",
    "expertise_level": "intermediate",
    "communication_style": "prefers concise answers with code examples",
    "dislikes": ["verbose explanations", "theoretical-only answers"],
    "timezone": "UTC+5:30"
  }
```

**How it's built:** Extracted from episodic memory by an LLM that reads conversation summaries and extracts persistent facts.

---

### 1.4 Procedural Memory

**What:** How to do things — workflows, SOPs, agent behaviours
**Capacity:** Unlimited
**Duration:** Permanent
**Use cases:** Custom tool usage patterns, learned optimisations, domain-specific procedures

```
Procedural memory example:
  "When the user asks for code review:
   1. First check for syntax errors (use ast.parse)
   2. Then check for security issues (use bandit)
   3. Then check for style (use ruff)
   4. Summarise all findings in order of severity
   Always include line numbers in feedback."
```

---

## 2. The Memory Retrieval Score

When retrieving memories, not all stored memories are equally relevant. A good retrieval system scores candidates on three dimensions:

```python
retrieval_score = (
    0.5 × relevance    +   # How semantically similar to the current query?
    0.3 × recency      +   # How recently was this memory created/accessed?
    0.2 × importance       # How important was this event when it occurred?
)
```

### Relevance
Cosine similarity between the embedding of the current context and the memory's embedding.

### Recency
Exponential decay: memories accessed more recently score higher.
```python
recency = 2 ** (-hours_since_last_access / half_life_hours)
# half_life = 168 hours (1 week) means week-old memory has 50% score
```

### Importance
Assigned at creation time — LLM rates importance on 1-10 scale.
```python
importance_prompt = f"On a scale of 1-10, how important is this for future interactions: '{event}'"
```

---

## 3. Context Window Management

The context window fills up. You need strategies to manage it.

### Strategy 1: Rolling Window
Keep the last N messages verbatim. Simple but loses older context entirely.

```python
def rolling_window(messages: list, max_messages: int = 20) -> list:
    system = [m for m in messages if m["role"] == "system"]
    conversation = [m for m in messages if m["role"] != "system"]
    return system + conversation[-max_messages:]
```

### Strategy 2: Summarisation
Compress old turns into a summary. Loses detail but preserves key points.

```python
def summarise_and_trim(messages: list, keep_recent: int = 6) -> list:
    system = [m for m in messages if m["role"] == "system"]
    conversation = [m for m in messages if m["role"] != "system"]
    
    if len(conversation) <= keep_recent:
        return system + conversation
    
    old_messages = conversation[:-keep_recent]
    recent = conversation[-keep_recent:]
    
    summary_text = summarise_with_llm(old_messages)
    summary_msg = {
        "role": "system",
        "content": f"[Previous conversation summary]: {summary_text}"
    }
    
    return system + [summary_msg] + recent
```

### Strategy 3: Hierarchical (Best of Both)

```
RECENT (verbatim):     Last 6 messages — full detail
MEDIUM (key points):   Messages 7-20 — bullet point summary
OLD (abstract):        Messages 21+ — one-sentence abstract
```

This mirrors human memory: recent events are vivid, older events are summarised.

---

## 4. Vector Memory (Semantic Search)

Long-term memory is stored as embeddings — dense vector representations that encode meaning. Retrieval finds vectors that are "close" in semantic space.

```
STORE PHASE:
  memory_text → embedding_model → [0.12, -0.34, 0.08, ...] (1536 dims)
  Store: (id, vector, metadata) in vector DB

RETRIEVE PHASE:
  query_text → embedding_model → query_vector
  Vector DB: find top-k memories by cosine similarity to query_vector
  Return: top-k memory texts
```

### Embedding Similarity

Two texts are "similar" if their vectors point in the same direction in high-dimensional space:

```
"Python is a programming language"  →  [0.12, -0.34, 0.08, ...]
"Python code for data science"      →  [0.11, -0.32, 0.09, ...]
"Banana is a yellow fruit"          →  [-0.45, 0.21, -0.67, ...]

Similarity("Python language", "Python data science") = 0.94 ✓
Similarity("Python language", "Banana fruit") = 0.12  ✗
```

---

## 5. Memory Architecture Decision Guide

| Scenario | Memory Type | Implementation |
|----------|-------------|----------------|
| Single-turn Q&A | Working (in-context) | Just use the prompt |
| Multi-turn chat (< 1 hour) | Working + rolling window | In-memory deque |
| Cross-session user personalization | Semantic memory | Redis/PostgreSQL |
| "What did we discuss last week?" | Episodic memory | Vector DB |
| Custom agent behavior per user | Procedural memory | Config files or DB |
| RAG knowledge base | Episodic + semantic | Vector DB (Chroma/Pinecone) |

---

## 6. Memory Safety and Privacy

Memory systems are high-risk surfaces for privacy violations:

**Risks:**
- Storing PII in memory that gets retrieved in wrong context
- Memory poisoning (malicious input designed to corrupt future behaviour)
- Cross-user memory leakage (user A's memories retrieved for user B)

**Mitigations:**
```
1. Namespace isolation: memories are strictly scoped by user_id
2. PII scanning: mask PII before storing to memory
3. TTL: auto-expire old memories (GDPR compliance)
4. Access control: agent can only read memories for authenticated user
5. Audit log: track all memory read/write operations
```

---

## 7. Common Memory Anti-Patterns

```
❌ ANTI-PATTERN 1: Storing everything
   → Memory becomes noisy, retrieval quality degrades
   ✅ FIX: Use importance scoring, only store memorable events

❌ ANTI-PATTERN 2: Retrieving memory every turn
   → Adds 100-300ms latency to every message
   ✅ FIX: Retrieve once per session at start, or only when needed

❌ ANTI-PATTERN 3: Unlimited context window growth
   → Eventually hits context limit, causes errors
   ✅ FIX: Implement rolling window + summarisation

❌ ANTI-PATTERN 4: No memory namespace isolation
   → User A's memories retrieved for User B
   ✅ FIX: Always filter by user_id in vector DB queries

❌ ANTI-PATTERN 5: Memory with no expiry
   → Stale memories cause outdated behaviour
   ✅ FIX: Set TTL on memory records (7 days, 30 days, 1 year)
```

---

## 8. Interview Questions

**Q: What are the four types of agent memory?**
A: Working (in-context, current session), Episodic (past events/interactions), Semantic (facts about entities/users), and Procedural (how-to knowledge and workflows). Each has different duration, capacity, and retrieval mechanisms.

**Q: How do you prevent the context window from overflowing?**
A: Three strategies: rolling window (keep last N messages), summarisation (compress old turns with an LLM), or hybrid (recent messages verbatim + older messages as a summary). The hybrid approach best mirrors human memory.

**Q: Why can't you just store everything in the context window?**
A: Context windows are expensive (you pay per token on every call), have hard size limits, and filling them with old irrelevant history degrades model performance. Long-term memory externalises storage and retrieves only what's relevant for the current turn.
