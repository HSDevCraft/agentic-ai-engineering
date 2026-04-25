# Building Your First Agent: From Theory to Code

## What Makes Something an "Agent"?

A single LLM call is **not** an agent. An agent requires:

| Requirement | Why it matters |
|---|---|
| **Tool use** | Agent can interact with the world, not just reason about it |
| **Iteration loop** | Agent keeps acting until the goal is achieved |
| **State tracking** | Agent remembers what it has done and seen |
| **Goal evaluation** | Agent knows when it is done |

The simplest possible agent is one tool + one loop + one goal check.

---

## 1. The Minimal Agent Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    MINIMAL AGENT                             │
│                                                              │
│  Input: User task                                           │
│       │                                                     │
│       ▼                                                     │
│  ┌────────────┐                                             │
│  │ LOOP (max  │◄─────────────────────────────────┐         │
│  │  N steps)  │                                   │         │
│  └─────┬──────┘                                   │         │
│        │                                          │         │
│        ▼                                          │         │
│  ┌────────────┐                                  │         │
│  │ LLM CALL  │ ── messages + tools ──► response  │         │
│  └─────┬──────┘                                   │         │
│        │                                          │         │
│   tool_calls?                                     │         │
│   ┌────┴────┐                                     │         │
│  YES       NO                                     │         │
│   │         │                                     │         │
│   ▼         ▼                                     │         │
│  Execute   Return ──► Output                      │         │
│  tools     response                               │         │
│   │                                               │         │
│   └───────────── append results ──────────────────┘         │
└─────────────────────────────────────────────────────────────┘
```

**This is the agent loop.** Every production agent, regardless of framework, is a variation of this.

---

## 2. Anatomy of the Agent Loop

### Step 1: Prepare Messages

The messages list is the agent's "working memory" for the current turn. It accumulates:

```python
messages = [
    # System prompt: defines agent identity and capabilities
    {"role": "system", "content": "You are a helpful assistant with tools."},
    
    # User message: the task to accomplish
    {"role": "user", "content": "What is 123 * 456?"},
    
    # After first LLM call — assistant's tool call request:
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_1", "type": "function",
         "function": {"name": "calculator", "arguments": '{"expression": "123*456"}'}}
    ]},
    
    # After executing the tool — tool result:
    {"role": "tool", "tool_call_id": "call_1", "content": "56088"},
    
    # After second LLM call — final response:
    {"role": "assistant", "content": "123 × 456 = 56,088"}
]
```

### Step 2: Call the LLM

```python
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=messages,
    tools=tool_definitions,  # What the agent can use
    tool_choice="auto",      # Let model decide when to use tools
    max_tokens=1000
)
```

`tool_choice` options:
- `"auto"` — model decides (recommended default)
- `"required"` — model MUST call a tool
- `"none"` — model CANNOT call tools
- `{"type": "function", "function": {"name": "X"}}` — force specific tool

### Step 3: Check Finish Reason

```python
finish_reason = response.choices[0].finish_reason

# "stop"        → model finished naturally (return response)
# "tool_calls"  → model wants to call tools (execute and loop)
# "length"      → hit max_tokens (handle truncation)
# "content_filter" → content was filtered (handle safely)
```

### Step 4: Execute Tools

```python
if finish_reason == "tool_calls":
    for tool_call in response.choices[0].message.tool_calls:
        function_name = tool_call.function.name
        arguments = json.loads(tool_call.function.arguments)
        
        # Dispatch to actual function
        result = execute_tool(function_name, arguments)
        
        # Append result to messages
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": str(result)
        })
```

---

## 3. System Prompt Design for Agents

The system prompt is the agent's identity, constraints, and operating instructions. A good system prompt:

```
✅ Defines the agent's role clearly
✅ Lists available tools and when to use them
✅ Sets behavioral constraints
✅ Handles edge cases proactively
✅ Is concise (every token costs money)
```

**Template:**
```
You are a [ROLE] with access to the following tools: [TOOL_LIST].

Your job is to [PRIMARY OBJECTIVE].

Guidelines:
- [BEHAVIORAL RULE 1]
- [BEHAVIORAL RULE 2]
- [WHEN TO USE TOOL X]
- [WHEN TO USE TOOL Y]

Constraints:
- [CONSTRAINT 1: what you cannot do]
- [CONSTRAINT 2: when to stop]
- [SAFETY RULE]
```

---

## 4. Safety Boundaries

Every agent needs hard boundaries:

### Max Iterations
```python
MAX_ITERATIONS = 15  # Never let agent loop more than this

for i in range(MAX_ITERATIONS):
    response = call_llm(messages)
    if response.finish_reason == "stop":
        break
    # ... execute tools
else:
    return "Agent reached maximum iterations without completing task."
```

### Tool Rate Limits
```python
tool_call_count = {}
MAX_CALLS_PER_TOOL = 5

def execute_tool(name, args):
    tool_call_count[name] = tool_call_count.get(name, 0) + 1
    if tool_call_count[name] > MAX_CALLS_PER_TOOL:
        return f"Error: {name} called too many times in this session"
    return actual_tool_functions[name](**args)
```

### Cost Guard
```python
total_tokens = 0
TOKEN_BUDGET = 10_000

def call_llm(messages):
    global total_tokens
    response = client.chat.completions.create(...)
    total_tokens += response.usage.total_tokens
    if total_tokens > TOKEN_BUDGET:
        raise BudgetExceededError(f"Token budget exceeded: {total_tokens}")
    return response
```

---

## 5. Debugging Your First Agent

### Print the Full Message Chain

The most valuable debugging technique is printing every message:

```python
def debug_messages(messages):
    for i, msg in enumerate(messages):
        role = msg.get("role", "?")
        content = msg.get("content", "")
        tool_calls = msg.get("tool_calls", [])
        
        print(f"\n[{i}] {role.upper()}")
        if content:
            print(f"  {content[:200]}")
        if tool_calls:
            for tc in tool_calls:
                fn = tc["function"]
                print(f"  → TOOL: {fn['name']}({fn['arguments'][:100]})")
```

### Common Issues

| Symptom | Likely Cause | Fix |
|---------|-------------|-----|
| Agent loops forever | `finish_reason == "stop"` never reached | Add max_iterations |
| Tool never called | Poor tool description or wrong `tool_choice` | Improve description, use `"required"` |
| Wrong tool parameters | Arguments not matching schema | Add `description` to each property |
| Agent ignores tool result | Tool result not added to messages | Append tool message correctly |
| Empty response | max_tokens too low | Increase max_tokens |

---

## 6. From Simple to Production Agent

```
SIMPLE AGENT                     PRODUCTION AGENT
────────────────────             ─────────────────────────────────
Single loop                  →   Circuit breaker + retry logic
No error handling            →   Per-tool error handling + fallbacks
No logging                   →   Structured logs with trace IDs
In-memory only               →   Persistent session storage
No cost tracking             →   Token counting + budget enforcement
Synchronous                  →   Async + streaming support
No safety filters            →   Input/output guardrails
Single model                 →   Model cascade (cheap → expensive)
```

Every production agent starts as a simple agent and gets hardened over time.

---

## 7. Interview Questions

**Q: Explain the agent loop in simple terms.**
A: The agent loop is a while loop that keeps calling the LLM until it's done. On each iteration: call the LLM with the current conversation, check if it wants to use a tool, execute the tool if needed and add the result to the conversation, repeat until the LLM signals it's finished.

**Q: What happens if you don't add tool results back to the messages list?**
A: The agent loses visibility of what the tool returned. On the next iteration it won't know whether the tool succeeded or failed, may re-call the same tool, and ultimately will either loop or give an answer based on missing information.

**Q: Why have a max_iterations limit?**
A: Without it, a bug (like a tool that always fails) can cause the agent to loop indefinitely. This can cause runaway costs, resource exhaustion, or hanging requests. Always set a hard upper bound.
