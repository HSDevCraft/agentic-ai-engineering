# 🚀 Agentic AI Cheatsheet

## Quick Reference Guide

---

## 1. Agent Loop Pattern

```python
while not done:
    # 1. Perceive
    observation = perceive(environment)
    
    # 2. Reason
    thought = llm.think(observation, memory, goal)
    
    # 3. Plan
    action = llm.decide_action(thought, available_tools)
    
    # 4. Act
    result = execute(action)
    
    # 5. Update
    memory.add(observation, action, result)
    done = check_goal_completion(result, goal)
```

---

## 2. ReAct Prompt Template

```
You have access to these tools: {tools}

Use this format:
Thought: [reasoning about what to do]
Action: [tool_name]
Action Input: {"param": "value"}
Observation: [tool result]
... (repeat as needed)
Thought: [final reasoning]
Action: Final Answer
Action Input: [response to user]
```

---

## 3. Tool Definition (OpenAI Format)

```python
{
    "type": "function",
    "function": {
        "name": "search_web",
        "description": "Search the web for information",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query"
                },
                "limit": {
                    "type": "integer",
                    "description": "Max results",
                    "default": 5
                }
            },
            "required": ["query"]
        }
    }
}
```

---

## 4. Memory Types

| Type | Purpose | Implementation |
|------|---------|----------------|
| **Buffer** | Keep all messages | `list[Message]` |
| **Window** | Keep last N | `list[-N:]` |
| **Summary** | Compress old | LLM summarization |
| **Vector** | Semantic search | ChromaDB/Pinecone |
| **Hybrid** | Combine strategies | Summary + Vector |

---

## 5. LangGraph Quick Start

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict

class State(TypedDict):
    messages: list
    next_step: str

def node_a(state: State) -> dict:
    return {"next_step": "b"}

def node_b(state: State) -> dict:
    return {"next_step": "end"}

graph = StateGraph(State)
graph.add_node("a", node_a)
graph.add_node("b", node_b)
graph.set_entry_point("a")
graph.add_edge("a", "b")
graph.add_edge("b", END)

app = graph.compile()
result = app.invoke({"messages": [], "next_step": ""})
```

---

## 6. CrewAI Quick Start

```python
from crewai import Agent, Task, Crew

researcher = Agent(
    role="Researcher",
    goal="Find accurate information",
    backstory="Expert researcher"
)

task = Task(
    description="Research AI agents",
    expected_output="Summary report",
    agent=researcher
)

crew = Crew(agents=[researcher], tasks=[task])
result = crew.kickoff()
```

---

## 7. Error Handling Pattern

```python
from tenacity import retry, stop_after_attempt, wait_exponential

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(min=1, max=60)
)
def call_llm(prompt):
    return client.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}]
    )
```

---

## 8. Circuit Breaker States

```
CLOSED ─── failures >= threshold ───► OPEN
   ▲                                    │
   │                              timeout
   │                                    │
   └──── successes >= threshold ◄─ HALF_OPEN
```

---

## 9. RAG Pipeline

```python
# 1. Chunk documents
chunks = chunk_document(doc, size=500, overlap=50)

# 2. Embed chunks
embeddings = embed_model.encode(chunks)

# 3. Store in vector DB
vector_db.add(chunks, embeddings)

# 4. Query
query_embedding = embed_model.encode(query)
relevant_chunks = vector_db.search(query_embedding, k=5)

# 5. Generate
context = "\n".join(relevant_chunks)
response = llm.generate(f"Context: {context}\n\nQuestion: {query}")
```

---

## 10. Key Metrics to Track

| Metric | Target | How to Measure |
|--------|--------|----------------|
| Latency P95 | < 30s | Request timing |
| Error Rate | < 1% | Failed/Total |
| Token Usage | Budget | API response |
| Hallucination | < 5% | Grounding check |
| User Satisfaction | > 4/5 | Feedback |

---

## 11. Cost Optimization

```python
def select_model(complexity: str) -> str:
    models = {
        "simple": "gpt-3.5-turbo",    # $0.0005/1K
        "medium": "gpt-4o-mini",      # $0.0015/1K  
        "complex": "gpt-4-turbo"      # $0.01/1K
    }
    return models.get(complexity, "gpt-3.5-turbo")
```

---

## 12. Guardrails Checklist

**Input:**
- [ ] Prompt injection detection
- [ ] PII detection
- [ ] Content policy check
- [ ] Length validation

**Output:**
- [ ] Hallucination check
- [ ] Harmful content filter
- [ ] Format validation
- [ ] PII redaction

---

## 13. Testing Pyramid

```
         /\
        /  \     E2E Tests (10%)
       /────\    Full user flows
      /      \
     /────────\  Integration Tests (20%)
    /          \ Agent + Tools + LLM
   /────────────\
  /              \ Unit Tests (70%)
 /────────────────\ Individual components
```

---

## 14. Interview Keywords

- **ReAct**: Reasoning + Acting pattern
- **CoT**: Chain-of-Thought prompting
- **RAG**: Retrieval-Augmented Generation
- **MRKL**: Modular Reasoning, Knowledge, Language
- **ToT**: Tree-of-Thought
- **HiL**: Human-in-the-Loop
- **Guardrails**: Safety mechanisms
- **Grounding**: Verifying against sources

---

## 15. Common Pitfalls

| Pitfall | Solution |
|---------|----------|
| Token overflow | Memory management |
| Hallucination | RAG + grounding checks |
| Infinite loops | Max iterations |
| Rate limits | Backoff + queuing |
| High costs | Model routing + caching |
| Prompt injection | Input validation |

---

**Keep this handy during development! 📌**
