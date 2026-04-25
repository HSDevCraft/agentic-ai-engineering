# Planning & Reasoning in AI Agents

## Why Planning Matters

An LLM without planning is a one-shot oracle — it reads a prompt and produces a response. An LLM with planning is an **agent** — it breaks a goal into steps, tracks progress, handles failures, and iterates until the goal is reached.

Planning is the bridge between intent ("research competitors and write a report") and execution (5 discrete tool calls in a specific order).

---

## 1. The Cognition Loop

Every planning system is a variation of this fundamental loop:

```
┌─────────────────────────────────────────────────────────────┐
│                    COGNITION LOOP                            │
│                                                              │
│   ┌──────────┐    ┌──────────┐    ┌──────────┐             │
│   │ PERCEIVE │───►│  THINK   │───►│   ACT    │             │
│   │          │    │          │    │          │             │
│   │ Read     │    │ Reason   │    │ Execute  │             │
│   │ context, │    │ Plan     │    │ tool /   │             │
│   │ state,   │    │ Decide   │    │ action   │             │
│   │ results  │    │          │    │          │             │
│   └──────────┘    └──────────┘    └──────────┘             │
│        ▲                                  │                 │
│        └──────────── OBSERVE ─────────────┘                 │
│                   (feedback)                                 │
└─────────────────────────────────────────────────────────────┘
```

The loop terminates when:
- The goal is achieved
- A maximum step limit is reached (safety bound)
- The agent determines the task is impossible

---

## 2. Planning Architectures

### 2.1 ReAct (Reasoning + Acting)

ReAct interleaves reasoning (Thought) and acting (Action) in a single loop. The agent reasons *before* each action, grounding its thinking in observations.

**Pattern:**
```
Thought: I need to find the current stock price of Apple
Action: web_search("AAPL stock price today")
Observation: Apple (AAPL) is trading at $189.30

Thought: I have the price. Now I need to check the 52-week high
Action: web_search("AAPL 52-week high 2024")
Observation: 52-week high is $199.62

Thought: I have both values, I can calculate the difference
Action: calculator("199.62 - 189.30")
Observation: 10.32

Thought: I have all the information needed
Action: finish("Apple is $10.32 (5.16%) below its 52-week high")
```

**Strengths:**
- Transparent reasoning — you can see why each action was taken
- Self-correcting — observations update the next thought
- Auditable — full trace of logic

**Weaknesses:**
- Sequential — cannot parallelize actions
- Expensive — every step costs LLM tokens
- Prone to "thought loops" if not grounded by observations

**Best for:** Research tasks, debugging, analysis workflows where reasoning transparency is important.

---

### 2.2 Plan-and-Execute

The agent creates a full plan first, then executes each step. The planner and executor can be separate models.

```
PHASE 1: PLANNING (happens once)
┌───────────────────────────────────────────────────────┐
│ Task: "Analyse Q3 sales and write a board report"    │
│                                                       │
│ Plan:                                                 │
│   Step 1: Load Q3 sales data from database           │
│   Step 2: Calculate revenue totals by region         │
│   Step 3: Compare against Q2 and Q3 last year        │
│   Step 4: Identify top 3 trends                      │
│   Step 5: Draft executive summary                    │
│   Step 6: Format as PDF report                       │
└───────────────────────────────────────────────────────┘

PHASE 2: EXECUTION (loops through steps)
  Execute Step 1 → Result
  Execute Step 2 → Result
  ...
  Replanning trigger: if Step 3 fails → re-plan remaining steps
```

**Strengths:**
- Parallelisable independent steps
- Cheaper planner model + cheaper executor model
- Clear task decomposition

**Weaknesses:**
- Upfront planning may be wrong (stale by step 3)
- Re-planning adds latency
- Requires good initial task understanding

**Best for:** Long workflows, data pipelines, document generation.

---

### 2.3 Tree of Thought (ToT)

Explores multiple reasoning paths simultaneously, pruning dead ends. Think of it as a search tree over possible reasoning chains.

```
                         GOAL
                          │
            ┌─────────────┼─────────────┐
            ▼             ▼             ▼
         Path A        Path B        Path C
         Score:0.8     Score:0.3     Score:0.6
            │             │(pruned)      │
       ┌────┴────┐                  ┌────┴────┐
       ▼         ▼                  ▼         ▼
    A→A1       A→A2             C→C1       C→C2
    Score:0.9  Score:0.5        Score:0.4  Score:0.7
       │
    ✅ BEST PATH: A→A1
```

**When to use:**
- Mathematical proofs
- Strategic planning (game-like scenarios)
- Complex multi-constraint problems

**Cost:** Branching factor × depth × token cost. Can be 10-100× more expensive than linear ReAct.

---

### 2.4 LATS (Language Agent Tree Search)

Combines Monte Carlo Tree Search with LLMs. The agent simulates future states and backtracks from dead ends.

```
Node = (State, Action, Reward, Children)

At each node:
  1. SELECT: choose most promising unexplored node (UCT formula)
  2. EXPAND: generate possible next actions
  3. SIMULATE: fast rollout to estimate value
  4. BACKPROPAGATE: update ancestor scores
```

**Best for:** Tasks with clearly defined success/failure (coding, puzzles, formal verification).

---

## 3. Task Decomposition

### Hierarchical Decomposition

Break goals recursively until steps are atomic (single tool call).

```
GOAL: "Prepare competitive analysis report"
│
├── SUBGOAL 1: Gather competitor data
│   ├── TASK 1.1: Search for Competitor A
│   ├── TASK 1.2: Search for Competitor B
│   └── TASK 1.3: Search for Competitor C
│
├── SUBGOAL 2: Analyse data
│   ├── TASK 2.1: Extract pricing
│   ├── TASK 2.2: Extract features
│   └── TASK 2.3: Extract market positioning
│
└── SUBGOAL 3: Generate report
    ├── TASK 3.1: Write executive summary
    ├── TASK 3.2: Create comparison table
    └── TASK 3.3: Write recommendations
```

**Rule of thumb:** Decompose until each step can be expressed as a single function call or API request.

---

### Dependency Graphs

Some tasks have dependencies (Task B requires Task A's output). Others are independent (Tasks A and B can run in parallel).

```
DEPENDENCY GRAPH:

fetch_data → clean_data ──┐
                          ├── merge → analyse → report
fetch_metadata ───────────┘

Independent:
  fetch_data || fetch_metadata  (can run in parallel)

Sequential:
  clean_data → merge → analyse → report
```

**Implementation pattern:**
```python
# Represent as DAG (Directed Acyclic Graph)
tasks = {
    "fetch_data": Task(id="fetch_data", dependencies=[]),
    "fetch_meta": Task(id="fetch_meta", dependencies=[]),
    "clean": Task(id="clean", dependencies=["fetch_data"]),
    "merge": Task(id="merge", dependencies=["clean", "fetch_meta"]),
    "analyse": Task(id="analyse", dependencies=["merge"]),
}

# Topological sort gives valid execution order
# All zero-dependency nodes can run in parallel
```

---

## 4. Reasoning Patterns

### Chain-of-Thought (CoT)

Prompt the model to reason step by step before answering. Dramatically improves performance on multi-step problems.

```
WITHOUT CoT:
  Q: "If a train travels 120km in 2h, what is the speed?"
  A: "60"  (often correct, but fragile)

WITH CoT:
  Q: "If a train travels 120km in 2h, what is the speed? Think step by step."
  A: "First, I identify the formula: speed = distance / time.
      Distance = 120km, Time = 2h.
      Speed = 120/2 = 60 km/h."
```

**Why it works:** Forces the model to "show its work", making intermediate reasoning explicit and catching errors before the final answer.

### Self-Consistency

Generate multiple reasoning paths, take the majority answer. Reduces variance on high-stakes reasoning.

```python
answers = []
for _ in range(5):  # sample_count
    answer = llm.reason(question, temperature=0.7)
    answers.append(extract_final_answer(answer))

# Majority vote
from collections import Counter
final_answer = Counter(answers).most_common(1)[0][0]
```

**Cost:** N× token usage. Use for critical decisions only.

### Reflection and Self-Critique

Agent critiques its own output before returning it.

```
Step 1: Generate initial answer
Step 2: "Review your answer. What could be wrong? What did you miss?"
Step 3: Generate revised answer incorporating the critique
Step 4: Return revised answer
```

---

## 5. Planning Failure Modes

| Failure Mode | Description | Mitigation |
|---|---|---|
| **Infinite loops** | Agent re-plans same step repeatedly | Max iteration limit + loop detection |
| **Plan drift** | Later steps diverge from original goal | Re-evaluate goal alignment each step |
| **Over-planning** | Complex plan for a simple task | Classify task complexity upfront |
| **Under-planning** | Missing steps discovered mid-execution | Re-plan on unexpected tool failures |
| **Hallucinated tools** | Agent plans to use a non-existent tool | Validate tool calls against tool registry |
| **Sequential bottleneck** | Not parallelising independent steps | Topological sort + async execution |

---

## 6. Practical Guidelines

### When to use each pattern:

| Task Type | Recommended Pattern | Why |
|-----------|---------------------|-----|
| Research & synthesis | ReAct | Needs adaptive reasoning |
| Data pipeline | Plan-and-Execute | Steps are well-defined |
| Mathematical reasoning | Chain-of-Thought | Needs step-by-step logic |
| High-stakes decisions | Self-Consistency | Reduces variance |
| Complex search | Tree of Thought | Explores multiple paths |
| Simple Q&A | Zero-shot | Over-engineering otherwise |

### Token Budget for Planning

```
PLANNING BUDGET (per request):

Planner call:     ~2,000 tokens  (task analysis + plan generation)
Per-step call:    ~1,000 tokens  (thought + action + observation)
Max steps:        10-15           (safety limit)
Total (10 steps): ~12,000 tokens

At GPT-4o-mini:   $0.002/request
At GPT-4o:        $0.065/request
```

Always set a `max_iterations` limit. Without it, bugs can generate runaway loops that cost hundreds of dollars.

---

## 7. Interview Questions

**Q: What is the difference between ReAct and Plan-and-Execute?**
A: ReAct interleaves reasoning and acting in a single loop — each action informs the next thought. Plan-and-Execute separates planning from execution, creating a full plan upfront and executing it sequentially. ReAct is more adaptive; Plan-and-Execute is more predictable.

**Q: How do you prevent an agent from looping forever?**
A: Three defences: (1) max_iterations hard limit, (2) loop detection (hash recent observations, stop if repeated), (3) confidence threshold (stop if the agent's self-assessed confidence hasn't improved in N steps).

**Q: When would you NOT use ReAct?**
A: When the task is well-structured and deterministic (data ETL pipelines), when latency is critical (each ReAct step adds an LLM call), or when the task is simple enough for a single LLM call.
