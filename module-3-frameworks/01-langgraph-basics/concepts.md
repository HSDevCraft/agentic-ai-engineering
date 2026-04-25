# LangGraph: State Machines for AI Agents

## What is LangGraph?

LangGraph is a library for building stateful, multi-step agent workflows as **directed graphs**. It provides:
- **Persistent state** across steps (survives restarts)
- **Conditional routing** (if/else branching in the workflow)
- **Cycles** (loops for iterative refinement)
- **Checkpointing** (pause and resume mid-execution)
- **Human-in-the-loop** (pause for human approval before continuing)

The core idea: model your agent as a graph where **nodes are processing steps** and **edges are transitions between steps**.

---

## 1. Core Concepts

### 1.1 State

State is the shared data structure that flows through the graph. Every node reads from state and writes updates to state.

```python
from typing import TypedDict, Annotated, List
import operator

class AgentState(TypedDict):
    # Messages accumulate — use operator.add to append
    messages: Annotated[List[dict], operator.add]
    
    # These get overwritten on each update
    current_step: str
    tool_results: dict
    error_count: int
    final_answer: str
```

**Key design decisions for state:**
- What data needs to persist across steps?
- Which fields accumulate (list append) vs overwrite?
- What is the minimal state needed? (keep it lean)

### 1.2 Nodes

Nodes are Python functions that take the current state and return state updates.

```python
def research_node(state: AgentState) -> dict:
    """Searches the web for relevant information."""
    query = state["messages"][-1]["content"]
    results = web_search(query)
    
    return {
        "messages": [{"role": "tool", "content": str(results)}],
        "current_step": "research_complete"
    }

# Returns only what changed — LangGraph merges updates with existing state
```

**Node rules:**
- Nodes are pure functions: same input → same output (when deterministic)
- Return only the state keys you're updating
- Never mutate the input state — return new values

### 1.3 Edges

Edges define how nodes connect.

```python
from langgraph.graph import StateGraph, END

graph = StateGraph(AgentState)

# Add nodes
graph.add_node("planner", plan_node)
graph.add_node("researcher", research_node)
graph.add_node("writer", write_node)

# Simple edge (always goes here)
graph.add_edge("planner", "researcher")

# Conditional edge (routing logic)
graph.add_conditional_edges(
    "researcher",
    route_after_research,   # function that returns next node name
    {
        "needs_more_research": "researcher",  # loop back
        "ready_to_write": "writer",           # proceed
        "error": "error_handler"              # handle errors
    }
)

# Terminal edge
graph.add_edge("writer", END)
```

---

## 2. The Agent Loop in LangGraph

```
┌─────────────────────────────────────────────────────────────┐
│                        GRAPH EXECUTION                       │
│                                                              │
│  START                                                       │
│    │                                                         │
│    ▼                                                         │
│  ┌───────────┐                                              │
│  │ agent     │ LLM decides: respond OR call tool            │
│  └─────┬─────┘                                              │
│        │                                                     │
│   should_continue()                                          │
│   ┌────┴─────────────┐                                      │
│  "tools"           "end"                                     │
│   │                  │                                       │
│   ▼                  ▼                                       │
│  ┌───────────┐     END                                      │
│  │ tools     │ Executes all tool calls                       │
│  └─────┬─────┘                                              │
│        │                                                     │
│        └──────► agent (loop back)                           │
└─────────────────────────────────────────────────────────────┘
```

```python
def should_continue(state: AgentState) -> str:
    """Routing function: decides next node based on state."""
    last_message = state["messages"][-1]
    
    # If LLM called tools, go to tools node
    if last_message.get("tool_calls"):
        return "tools"
    
    # Otherwise we're done
    return "end"
```

---

## 3. Checkpointing: Pause and Resume

Checkpointing saves graph state to a persistent store after each node execution. This enables:
- **Resume after failure** — if the agent crashes at step 5, restart from step 4
- **Human-in-the-loop** — pause at critical steps for human review
- **Audit trail** — complete history of every state transition

### Setting Up a Checkpointer

```python
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.memory import MemorySaver

# Development: in-memory
memory_checkpointer = MemorySaver()

# Production: SQLite (persistent)
sqlite_checkpointer = SqliteSaver.from_conn_string("checkpoints.db")

# Production: PostgreSQL
# from langgraph.checkpoint.postgres import PostgresSaver
# pg_checkpointer = PostgresSaver.from_conn_string(DATABASE_URL)

# Compile graph WITH checkpointer
app = graph.compile(checkpointer=sqlite_checkpointer)
```

### Using Thread IDs for Session Management

```python
config = {"configurable": {"thread_id": "session_abc123"}}

# First run
result = app.invoke({"messages": [user_message]}, config=config)

# Resume same thread later (state persists in checkpointer)
result = app.invoke({"messages": [follow_up]}, config=config)

# All state from previous runs is available
state = app.get_state(config)
print(state.values["messages"])  # Full conversation history
```

---

## 4. Human-in-the-Loop

The most powerful LangGraph feature. Pause execution mid-graph and wait for human input.

### Interrupt Before Dangerous Actions

```python
# Compile with interrupt_before
app = graph.compile(
    checkpointer=checkpointer,
    interrupt_before=["send_email", "delete_file", "transfer_funds"]
)

# When graph reaches "send_email" node, it PAUSES
result = app.invoke(input_data, config)
# → returns None, graph is suspended

# Human reviews what the agent wants to do
pending_state = app.get_state(config)
print(pending_state.values["pending_email"])

# Human approves
app.invoke(None, config)  # Resume

# Or human modifies the state before resuming
app.update_state(config, {"pending_email": modified_email})
app.invoke(None, config)
```

### Interrupt After for Review

```python
app = graph.compile(
    checkpointer=checkpointer,
    interrupt_after=["draft_content"]  # Review content before publishing
)
```

---

## 5. State Reducers: Controlling State Merges

By default, LangGraph replaces state values. For lists, you often want to append.

```python
import operator
from typing import Annotated

class State(TypedDict):
    # These REPLACE on each update:
    status: str
    current_tool: str
    
    # These APPEND on each update (using reducer):
    messages: Annotated[list, operator.add]
    tool_results: Annotated[list, operator.add]
    errors: Annotated[list, operator.add]
    
    # Custom reducer:
    scores: Annotated[dict, lambda old, new: {**old, **new}]  # merge dicts
```

---

## 6. Subgraphs

Complex workflows can be composed from smaller graphs:

```python
# Define research subgraph
research_graph = StateGraph(ResearchState)
research_graph.add_node("search", search_node)
research_graph.add_node("summarise", summarise_node)
research_graph.add_edge("search", "summarise")
research_graph.add_edge("summarise", END)
research_app = research_graph.compile()

# Use subgraph as a node in parent graph
def research_step(state: ParentState) -> dict:
    result = research_app.invoke({"query": state["task"]})
    return {"research_results": result["summary"]}

parent_graph.add_node("research", research_step)
```

---

## 7. LangGraph vs Raw Agent Loop

| Feature | Raw Agent Loop | LangGraph |
|---------|---------------|-----------|
| Persistence | Manual implementation | Built-in checkpointer |
| Branching | if/else in code | Conditional edges (visual) |
| Human-in-loop | Manual pause/resume | `interrupt_before/after` |
| State management | Custom | Typed state with reducers |
| Visualisation | None | `graph.get_graph().draw_mermaid()` |
| Streaming | Manual | `app.stream()` built-in |
| Multi-agent | Hard to coordinate | First-class subgraphs |
| Debugging | Print statements | Full state history in checkpointer |

---

## 8. When to Use LangGraph

**Use LangGraph when:**
- Your agent has complex branching logic
- You need persistence (sessions that resume)
- You need human-in-the-loop at specific steps
- You're building multi-agent workflows
- You need the full execution history for debugging/auditing

**Don't need LangGraph when:**
- Simple single-loop agent (< 5 steps, no branching)
- One-shot tasks (no session continuity)
- Team unfamiliar with graph abstractions

---

## 9. Interview Questions

**Q: What problem does LangGraph solve that a simple agent loop doesn't?**
A: Three main problems: (1) state persistence — LangGraph checkpointers save state to disk, enabling sessions to resume after failure or restart; (2) complex routing — conditional edges express branching logic more clearly than nested if/else in a loop; (3) human-in-the-loop — built-in support for pausing execution mid-graph for human review.

**Q: What is a thread_id in LangGraph?**
A: A thread_id identifies a unique conversation or session. All checkpointed state is scoped to a thread_id. Multiple calls with the same thread_id share and accumulate state (enabling multi-turn conversation). Different thread_ids are completely independent sessions.

**Q: How does LangGraph handle parallel execution?**
A: LangGraph supports fan-out by adding edges from one node to multiple nodes simultaneously. If nodes A and B both have an incoming edge from the same source, and both feed into a final node, LangGraph executes A and B in parallel and waits for both before proceeding to the final node. This is implemented using asyncio under the hood.
