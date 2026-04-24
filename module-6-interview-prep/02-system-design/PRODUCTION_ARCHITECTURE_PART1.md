# Production System Design: GenAI & Agentic AI — Part 1
## Core Architecture, GenAI Components, Agentic Design

---

## 1. Core Architecture

### 1.1 High-Level System Overview

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                              CLIENT LAYER                                        │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐          │
│  │ Web App  │  │ Mobile   │  │ Slack    │  │ API      │  │ Voice    │          │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘          │
└───────┼─────────────┼─────────────┼─────────────┼─────────────┼─────────────────┘
        └─────────────┴─────────────┼─────────────┴─────────────┘
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                              API GATEWAY                                         │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐            │
│  │ Auth/JWT    │  │ Rate Limit  │  │ Load        │  │ Request     │            │
│  │ Validation  │  │ Per User    │  │ Balancer    │  │ Router      │            │
│  └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘            │
└─────────────────────────────────────┬───────────────────────────────────────────┘
                                      │
        ┌─────────────────────────────┼─────────────────────────────┐
        ▼                             ▼                             ▼
┌───────────────┐           ┌───────────────┐           ┌───────────────┐
│  SYNC PATH    │           │  ASYNC PATH   │           │  STREAM PATH  │
│  (< 5s tasks) │           │  (long tasks) │           │  (real-time)  │
└───────┬───────┘           └───────┬───────┘           └───────┬───────┘
        │                           │                           │
        ▼                           ▼                           ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                           ORCHESTRATION LAYER                                    │
│  ┌─────────────────────────────────────────────────────────────────────────┐   │
│  │                        REQUEST CLASSIFIER                                │   │
│  │   Simple Q&A → GenAI Path    |    Complex Task → Agentic Path           │   │
│  └─────────────────────────────────────────────────────────────────────────┘   │
│  ┌──────────────────────┐              ┌──────────────────────┐                │
│  │     GENAI ENGINE     │              │    AGENT ENGINE      │                │
│  │  • Prompt Builder    │              │  • Planner           │                │
│  │  • Context Manager   │              │  • Executor          │                │
│  │  • RAG Retriever     │              │  • Tool Router       │                │
│  │  • LLM Caller        │              │  • Memory Manager    │                │
│  └──────────────────────┘              └──────────────────────┘                │
└─────────────────────────────────────────────────────────────────────────────────┘
                                      │
        ┌─────────────────────────────┼─────────────────────────────┐
        ▼                             ▼                             ▼
┌───────────────┐           ┌───────────────┐           ┌───────────────┐
│  LLM LAYER    │           │  TOOL LAYER   │           │  DATA LAYER   │
│ OpenAI/Claude │           │ Search, Code  │           │ Vector/SQL    │
│ Local (Ollama)│           │ APIs, Actions │           │ Redis, S3     │
└───────────────┘           └───────────────┘           └───────────────┘
```

### 1.2 Request Flow Types

#### Single-Shot Generation (GenAI Path)
```
User Query → [Input Guardrails] → [Context Assembly] → [LLM Call] → [Output Guardrails] → Response
                    │                    │
                    │                    ├── System Prompt
                    │                    ├── Few-shot Examples
                    │                    ├── RAG Context
                    │                    └── User Query
                    │
                    └── Block harmful input early (save tokens)
```

#### Multi-Step Agent Workflow (Agentic Path)
```
User Task → [PLANNER] → [EXECUTION LOOP] → [Final Response]
                              │
                    ┌─────────┴─────────┐
                    │  For each step:   │
                    │  1. Observe       │
                    │  2. Think (LLM)   │
                    │  3. Act (tool)    │
                    │  4. Update memory │
                    └───────────────────┘
```

### 1.3 Component Responsibilities

| Component | Responsibility | Tech Options |
|-----------|---------------|--------------|
| API Gateway | Auth, rate limit, routing | Kong, AWS API Gateway |
| Request Classifier | Route GenAI vs Agent | Fine-tuned model / rules |
| GenAI Engine | Single-turn + RAG | LangChain, LlamaIndex |
| Agent Engine | Multi-step + tools | LangGraph, custom |
| LLM Layer | Model abstraction | LiteLLM, custom router |

### 1.4 Trade-off: Monolith vs Microservices

| Aspect | Monolith | Microservices |
|--------|----------|---------------|
| Latency | Lower (no hops) | +50-100ms/call |
| Complexity | Simple | Complex |
| Scaling | All or nothing | Per component |
| Best for | MVP, < 5 engineers | Platform, > 10 engineers |

**Recommendation:** Start monolith. Extract services when bottlenecks appear.

---

## 2. GenAI Components

### 2.1 Prompt Engineering Strategies

```
┌────────────────────────────────────────────────────────────┐
│               PROMPT STRATEGY SELECTOR                      │
├────────────────────────────────────────────────────────────┤
│ Task Type              │ Strategy         │ When           │
│────────────────────────┼──────────────────┼────────────────│
│ Simple factual         │ Zero-shot        │ Common tasks   │
│ Format-specific        │ Few-shot (3-5)   │ JSON, tables   │
│ Complex reasoning      │ Chain-of-Thought │ Math, logic    │
│ Knowledge-intensive    │ RAG              │ Private data   │
│ Multi-step analysis    │ ReAct            │ Research       │
│ High-stakes            │ Self-consistency │ Critical       │
└────────────────────────────────────────────────────────────┘
```

#### Chain-of-Thought Patterns
```
STANDARD: "Think step by step before answering."

STRUCTURED:
"Before answering:
1. Identify key entities
2. List relevant facts
3. Reason through implications
4. State conclusion with confidence"

SELF-VERIFICATION:
"1. Provide initial answer
2. List ways it could be wrong
3. Check each against evidence
4. Provide final answer"
```

### 2.2 Model Selection Matrix

| Model | Cost/1K | Latency | Best For |
|-------|---------|---------|----------|
| **GPT-4o** | $0.005 / $0.015 | ~2s | Best quality, tools |
| **GPT-4o-mini** | $0.00015 / $0.0006 | ~500ms | Fast, cheap, good |
| **Claude 3.5 Sonnet** | $0.003 / $0.015 | ~1.5s | Long context, code |
| **Claude 3 Haiku** | $0.00025 / $0.00125 | ~300ms | Fastest cloud |
| **Llama 3.1 8B** | Free | ~200ms | Privacy, local |
| **Llama 3.1 70B** | Free | ~2s | Quality + private |

#### Model Selection Decision Tree
```
                    Is privacy critical?
                    /                 \
                  Yes                  No
                   │                    │
            Local LLM              Cost sensitive?
         (Llama 3.1 8B)            /         \
                                 Yes          No
                                  │            │
                           GPT-4o-mini    Complex reasoning?
                                          /          \
                                        Yes           No
                                         │             │
                                      GPT-4o      GPT-4o-mini
```

### 2.3 Context Management

#### Token Budget Architecture
```
┌────────────────────────────────────────────┐
│        CONTEXT WINDOW (128K example)       │
├────────────────────────────────────────────┤
│ System Prompt:        500 tokens (fixed)   │
│ Few-shot Examples:    0-2000 tokens        │
│ RAG Context:          up to 8000 tokens    │
│ Conversation History: up to 4000 tokens    │
│ User Query:           50-500 tokens        │
│────────────────────────────────────────────│
│ OUTPUT RESERVE:       4000 tokens          │
└────────────────────────────────────────────┘
```

#### Context Compression Strategies

1. **Rolling Window**: Keep last N messages
2. **Summarisation**: Compress old turns via LLM
3. **Hybrid**: Recent verbatim + older summarised

```python
def compress_history(messages, budget):
    if count_tokens(messages) <= budget:
        return messages
    
    recent = messages[-6:]  # Last 6 always verbatim
    old = messages[:-6]
    
    if old:
        summary = llm_summarise(old)
        return [{"role": "system", "content": f"[Summary]\n{summary}"}] + recent
    
    return recent
```

---

## 3. Agentic AI Design

### 3.1 Agent Architecture Patterns

#### Pattern 1: ReAct (Reasoning + Acting)
```
Task: "Weather in Tokyo in Fahrenheit"

Step 1:
  THOUGHT: Need weather first, then convert
  ACTION:  get_weather(city="Tokyo")
  OBSERVE: {"temp_celsius": 22}

Step 2:
  THOUGHT: Got 22°C, convert to F
  ACTION:  calculator("22 * 9/5 + 32")
  OBSERVE: 71.6

Step 3:
  THOUGHT: Have all info
  ACTION:  finish("Tokyo: 22°C (71.6°F)")
```

#### Pattern 2: Plan-and-Execute
```
Task: "Analyse Q3 sales, create report"

PLAN:
  1. Load Q3 data from DB
  2. Calculate metrics
  3. Generate charts
  4. Write summary
  5. Export PDF

EXECUTE: Run each step, re-plan if failures occur
```

#### Pattern 3: Multi-Agent (Supervisor-Worker)
```
                    ┌────────────┐
                    │ SUPERVISOR │
                    └─────┬──────┘
           ┌──────────────┼──────────────┐
           ▼              ▼              ▼
    ┌──────────┐   ┌──────────┐   ┌──────────┐
    │ RESEARCH │   │ ANALYST  │   │ WRITER   │
    │  AGENT   │   │  AGENT   │   │  AGENT   │
    │          │   │          │   │          │
    │ web_search│   │ calculator│  │ doc_edit │
    │ news_api │   │ sql_query│   │ formatter│
    └──────────┘   └──────────┘   └──────────┘
```

### 3.2 Memory Systems

```
┌─────────────────────────────────────────────────────────────┐
│                    MEMORY TAXONOMY                           │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│ SHORT-TERM (Working Memory)                                  │
│ ───────────────────────────                                 │
│ Duration: Single session                                     │
│ Storage:  In-context (prompt)                               │
│ Content:  Current conversation, recent tool results         │
│ Tech:     Redis (TTL) or in-memory                          │
│                                                              │
│ LONG-TERM (Persistent)                                       │
│ ──────────────────────                                      │
│ Duration: Days/months                                        │
│ Storage:  Vector DB + SQL                                   │
│ Content:  Preferences, past interactions, learned facts     │
│                                                              │
│ Sub-types:                                                   │
│ ┌─────────────┐ ┌─────────────┐ ┌─────────────┐            │
│ │ EPISODIC    │ │ SEMANTIC    │ │ PROCEDURAL  │            │
│ │ (events)    │ │ (facts)     │ │ (how-to)    │            │
│ │             │ │             │ │             │            │
│ │ "Asked about│ │ "Prefers    │ │ "Always use │            │
│ │  budget on  │ │  Python"    │ │  code blocks│            │
│ │  March 15"  │ │             │ │  for code"  │            │
│ └─────────────┘ └─────────────┘ └─────────────┘            │
└─────────────────────────────────────────────────────────────┘
```

#### Memory Retrieval Scoring
```
final_score = (
    0.5 × relevance +      # cosine similarity
    0.3 × recency +        # exponential decay
    0.2 × importance       # LLM-judged importance
)
```

### 3.3 Tool System Design

#### Tool Definition (OpenAI Format)
```python
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search web for current info",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "num_results": {"type": "integer", "default": 5}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "send_email",
            "description": "Send email. REQUIRES CONFIRMATION.",
            "parameters": {...},
            "x-requires-confirmation": True  # Custom flag
        }
    }
]
```

#### Tool Execution Pipeline
```
LLM Tool Call
     │
     ▼
┌─────────────┐
│ VALIDATION  │ Schema check, injection detect
└─────┬───────┘
      │ Pass
      ▼
┌─────────────┐
│ AUTHORIZE   │ User allowed? Rate limit OK?
└─────┬───────┘
      │ Pass
      ▼
┌─────────────┐     ┌────────────┐
│ EXECUTE     │────►│ SANDBOX    │ Docker, timeout
└─────┬───────┘     └────────────┘
      │
      ▼
┌─────────────┐
│ SANITISE    │ Truncate, clean output
└─────┬───────┘
      │
      ▼
┌─────────────┐
│ AUDIT LOG   │ Tool, params, result, user
└─────────────┘
```

---

## Trade-offs Summary: Part 1

| Decision | Option A | Option B | Choose A when | Choose B when |
|----------|----------|----------|---------------|---------------|
| Architecture | Monolith | Microservices | MVP, small team | Platform, scale needed |
| Prompt | Zero-shot | Few-shot | Simple tasks | Format-specific |
| Model | GPT-4o | GPT-4o-mini | Quality critical | Cost sensitive |
| Memory | In-context | Vector DB | Short sessions | Long-term recall |
| Agent | Single | Multi-agent | Simple tasks | Parallel subtasks |

---

**Continue to Part 2:** Data Layer, Scalability, Reliability
