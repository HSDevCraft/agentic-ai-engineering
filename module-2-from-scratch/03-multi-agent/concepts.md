# Multi-Agent Systems: Architecture and Communication

## Why Multiple Agents?

A single agent is constrained by:
- Context window size (everything must fit in ~128K tokens)
- Sequential execution (one step at a time)
- Generalist limitation (one model trying to do everything)
- Single point of failure

Multiple agents overcome these by dividing work, enabling parallelism, and allowing specialisation.

```
SINGLE AGENT:
  One LLM does: research + analysis + writing + code + review
  → Context fills up quickly
  → Each capability is average at best
  → Slow (sequential)

MULTI-AGENT:
  Research Agent  → specialised retrieval + synthesis
  Analyst Agent   → specialised data analysis + statistics
  Writer Agent    → specialised long-form content
  Code Agent      → specialised programming
  Review Agent    → specialised quality checking
  → Each agent excels at its domain
  → Can run in parallel
  → Easier to debug (isolate which agent failed)
```

---

## 1. Multi-Agent Patterns

### 1.1 Supervisor-Worker Pattern

A supervisor agent breaks down the task and delegates to specialised workers. Workers report back, supervisor synthesises.

```
                ┌─────────────────┐
                │   SUPERVISOR    │
                │                 │
                │  - Task break   │
                │  - Delegation   │
                │  - Synthesis    │
                └────────┬────────┘
                         │ delegate
        ┌────────────────┼────────────────┐
        ▼                ▼                ▼
┌──────────────┐  ┌──────────────┐  ┌──────────────┐
│ RESEARCH     │  │  ANALYSIS    │  │  WRITING     │
│ WORKER       │  │  WORKER      │  │  WORKER      │
│              │  │              │  │              │
│ web_search   │  │ sql_query    │  │ draft_section│
│ summarise    │  │ statistics   │  │ format_doc   │
└──────┬───────┘  └──────┬───────┘  └──────┬───────┘
       │                 │                 │
       └─────────────────┴─────────────────┘
                         │ results
                         ▼
                ┌─────────────────┐
                │   SUPERVISOR    │ synthesises and returns
                └─────────────────┘
```

**Best for:** Complex tasks with clear subtasks that require different expertise.

**Supervisor responsibilities:**
- Decompose the task into clear assignments
- Assign work to appropriate workers
- Track completion of each worker task
- Handle worker failures (retry with different worker or modify task)
- Synthesise partial results into coherent final output

---

### 1.2 Pipeline Pattern

Agents form a sequential chain where each agent's output is the next agent's input.

```
Raw Text
   │
   ▼
┌─────────────────┐
│ EXTRACTOR AGENT │ Extract structured data from raw text
│                 │
│ output: JSON    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ VALIDATOR AGENT │ Check data quality, flag issues
│                 │
│ output: JSON +  │
│ validation_report│
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ ENRICHER AGENT  │ Add external data (pricing, descriptions)
│                 │
│ output: enriched│
│ JSON            │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ FORMATTER AGENT │ Output as report / spreadsheet / API response
└─────────────────┘
```

**Best for:** ETL pipelines, document processing, content transformation workflows.

**Limitation:** Sequential — one slow agent blocks all subsequent agents.

---

### 1.3 Fan-Out / Fan-In Pattern

One orchestrator fans out identical tasks to multiple workers in parallel, then aggregates results.

```
Task: "Research 5 competitors"
        │
        ▼
  ORCHESTRATOR
        │
   ┌────┼────┐────┐────┐
   ▼    ▼    ▼    ▼    ▼
 Res1  Res2  Res3  Res4  Res5
 (parallel — run simultaneously)
   │    │    │    │    │
   └────┴────┴────┴────┘
              │
              ▼
         AGGREGATOR
         (merge 5 reports into 1)
```

**Latency gain:** 5× speedup vs sequential (all 5 research calls happen simultaneously).

**Implementation:**
```python
import asyncio

async def fan_out_research(competitors: List[str]) -> dict:
    tasks = [research_competitor(c) for c in competitors]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    # Fan-in: aggregate
    successful = {c: r for c, r in zip(competitors, results) if not isinstance(r, Exception)}
    failed = [c for c, r in zip(competitors, results) if isinstance(r, Exception)]
    
    return {"results": successful, "failed": failed}
```

---

### 1.4 Debate Pattern

Multiple agents with different perspectives argue, critique each other's positions, and converge on a better answer.

```
Question: "Should we use microservices or monolith for this project?"

Agent A (Microservices Advocate):
  "Microservices offer independent scaling, technology diversity..."

Agent B (Monolith Advocate):
  "A monolith is simpler to develop, test, and deploy initially..."

Agent C (Moderator/Critic):
  "Agent A, you haven't addressed deployment complexity..."
  "Agent B, you haven't addressed scaling at 100k users..."

Round 2:
  A responds to B's critique...
  B responds to A's critique...

Synthesis Agent:
  "Based on this project's scale and team size, the evidence
   suggests a monolith with a modular internal structure..."
```

**Best for:** High-stakes decisions where multiple perspectives reduce single-model bias.

---

### 1.5 Recursive / Nested Agents

An agent can spawn sub-agents for complex subtasks.

```
PARENT AGENT: "Write a technical blog post"
  │
  ├── Spawns: OUTLINE AGENT
  │   → Returns: [Introduction, Background, Deep Dive, Conclusion]
  │
  ├── Spawns: SECTION WRITER (×4, parallel)
  │   → Each writes one section
  │
  ├── Spawns: FACT CHECKER
  │   → Verifies claims in the draft
  │
  └── PARENT synthesises and polishes final post
```

**Risk:** Unbounded recursion. Set maximum nesting depth (typically 3-4 levels).

---

## 2. Agent Communication Protocols

### 2.1 Direct Message Passing

```python
@dataclass
class AgentMessage:
    id: str
    sender_id: str
    recipient_id: str
    message_type: str    # "task", "result", "error", "clarification"
    content: Any
    timestamp: datetime
    correlation_id: str  # Links request to response
    priority: int = 1    # 1=high, 2=medium, 3=low
```

### 2.2 Shared State (Blackboard)

All agents read/write to a shared state object. Useful for LangGraph-style workflows.

```python
@dataclass
class SharedState:
    task: str
    partial_results: Dict[str, Any]
    completed_agents: Set[str]
    errors: List[str]
    final_result: Optional[str] = None
    
    # Thread-safe updates
    _lock: Lock = field(default_factory=Lock)
    
    def update(self, agent_id: str, result: Any):
        with self._lock:
            self.partial_results[agent_id] = result
            self.completed_agents.add(agent_id)
```

### 2.3 Message Queue (Async)

For loose coupling and high throughput:

```
PRODUCER                   QUEUE                    CONSUMER
Research Agent → [{task1}, {task2}, {task3}] → Writer Agent (3 workers)
                   ↑                           ↑
               Task arrives               Worker picks up
               immediately               when available
```

---

## 3. Coordination Challenges

### 3.1 Result Aggregation

Multiple agents produce partial results. How do you combine them?

```python
AGGREGATION STRATEGIES:

1. CONCAT: Simply append all results
   → Good for independent sections (research report)
   → Bad for conflicting information

2. VOTE: Take majority answer
   → Good for factual questions
   → Requires odd number of agents

3. MERGE (LLM): Pass all results to a synthesis LLM
   → Good for complex integration
   → Expensive (extra LLM call)

4. HIERARCHICAL: Results feed upward through hierarchy
   → Good for structured reports
   → Requires clear hierarchy
```

### 3.2 Handling Agent Failures

```python
async def execute_with_failover(primary_agent, fallback_agent, task):
    try:
        return await asyncio.wait_for(
            primary_agent.execute(task),
            timeout=30.0  # 30 second timeout
        )
    except (asyncio.TimeoutError, AgentError) as e:
        logger.warning(f"Primary failed: {e}, using fallback")
        return await fallback_agent.execute(task)
```

### 3.3 Avoiding Circular Dependencies

In complex multi-agent systems, Agent A may need Agent B's output, which needs Agent A's output — a deadlock.

**Prevention:** Model the workflow as a Directed Acyclic Graph (DAG). If adding an edge would create a cycle, the design is invalid.

---

## 4. When NOT to Use Multi-Agent

Multi-agent adds latency overhead (inter-agent communication), complexity, and debugging difficulty. Use a single agent when:

| Condition | Use Single Agent |
|---|---|
| Task is simple and sequential | ✓ |
| Context window is sufficient | ✓ |
| No parallelisable subtasks | ✓ |
| Team is small, debugging is hard | ✓ |
| Latency budget is tight | ✓ |

**Rule:** Start with a single agent. Add agents when you hit: context limits, quality issues from generalist models, or parallelisation needs.

---

## 5. Interview Questions

**Q: When should you use multi-agent vs single agent?**
A: Multi-agent is warranted when the task has clearly separable subtasks that benefit from specialisation, when parallelisation would meaningfully reduce latency, or when the task exceeds a single agent's context window. For simple or short tasks, single-agent avoids the overhead of coordination.

**Q: How do you prevent one agent from overriding another's work?**
A: Use immutable result objects (agents produce new results, not modify existing ones), shared state with locks for concurrent writes, or a coordinator that owns all writes to the shared state. The fan-out/fan-in pattern naturally avoids conflicts because agents work on disjoint tasks.

**Q: What are the failure modes in multi-agent systems?**
A: (1) Cascade failures — one agent failing breaks dependent agents; (2) Result inconsistency — agents produce contradictory outputs; (3) Circular dependencies — A waits for B which waits for A; (4) Context loss — each agent starts without the context of previous agents. Mitigations: timeout + retry on each agent, synthesis step to resolve conflicts, DAG validation, and passing relevant context with each task.
