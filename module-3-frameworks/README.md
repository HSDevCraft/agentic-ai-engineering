# Module 3: Framework-Based Development

## 🎯 Learning Objectives

By the end of this module, you will:
- Master LangGraph for building stateful agent workflows
- Use CrewAI for multi-agent orchestration
- Implement type-safe agents with PydanticAI
- Understand trade-offs between different frameworks
- Know when to use each framework

---

## 📚 Module Structure

### Week 5: LangGraph Deep Dive

| Day | Topic | File |
|-----|-------|------|
| 1 | LangGraph Fundamentals | `01-langgraph-basics/fundamentals.py` |
| 2 | Building Graphs | `02-building-graphs/conditional_graphs.py` |
| 3 | State Management | `03-state-management/persistence.py` |
| 4 | Human-in-the-Loop | `04-human-in-loop/interrupts.py` |
| 5 | Project | `05-langgraph-project/multi_agent.py` |

### Week 6: CrewAI & PydanticAI

| Day | Topic | File |
|-----|-------|------|
| 1 | CrewAI Fundamentals | `06-crewai-basics/crew_setup.py` |
| 2 | CrewAI Advanced | `07-crewai-advanced/custom_tools.py` |
| 3 | PydanticAI Basics | `08-pydantic-ai/type_safe_agents.py` |
| 4 | PydanticAI Advanced | `09-pydantic-advanced/structured_outputs.py` |
| 5 | Framework Comparison | `10-comparison/framework_analysis.md` |

---

## 🔄 Framework Comparison

| Feature | LangGraph | CrewAI | PydanticAI |
|---------|-----------|--------|------------|
| **Primary Use** | Complex workflows | Multi-agent teams | Type-safe agents |
| **Learning Curve** | Steep | Moderate | Easy |
| **Flexibility** | Very High | Moderate | High |
| **Type Safety** | Low | Low | Very High |
| **State Management** | Excellent | Basic | Good |
| **Human-in-Loop** | Built-in | Limited | Manual |
| **Debugging** | Graph visualization | Logs | Type errors |

---

## 🏗️ When to Use Each Framework

### LangGraph
✅ **Use when:**
- Building complex, stateful workflows
- Need fine-grained control over agent behavior
- Require checkpointing and persistence
- Building production systems with strict requirements

❌ **Avoid when:**
- Simple, single-agent tasks
- Quick prototyping
- Team unfamiliar with graph concepts

### CrewAI
✅ **Use when:**
- Multi-agent collaboration is core requirement
- Role-based agent teams
- Rapid prototyping of agent systems
- Less technical team members need to understand

❌ **Avoid when:**
- Need fine-grained control
- Complex state management required
- High-performance requirements

### PydanticAI
✅ **Use when:**
- Type safety is critical
- Working with structured data
- Want excellent IDE support
- Building APIs with strict contracts

❌ **Avoid when:**
- Complex multi-agent systems
- Need built-in workflow orchestration
- Prefer declarative over code-first

---

## 📁 Files in This Module

```
module-3-frameworks/
├── README.md
├── 01-langgraph-basics/
│   ├── fundamentals.py
│   └── concepts.md
├── 02-building-graphs/
│   ├── conditional_graphs.py
│   └── cycles_and_branches.py
├── 03-state-management/
│   ├── persistence.py
│   └── checkpointing.py
├── 04-human-in-loop/
│   ├── interrupts.py
│   └── approval_flows.py
├── 05-langgraph-project/
│   └── multi_agent.py
├── 06-crewai-basics/
│   ├── crew_setup.py
│   └── agents_tasks.py
├── 07-crewai-advanced/
│   ├── custom_tools.py
│   └── callbacks.py
├── 08-pydantic-ai/
│   ├── type_safe_agents.py
│   └── basics.md
├── 09-pydantic-advanced/
│   └── structured_outputs.py
└── 10-comparison/
    ├── framework_analysis.md
    └── benchmark_results.py
```

---

## ✅ Assignments

1. **Assignment 3.1**: Build a customer support workflow with LangGraph
2. **Assignment 3.2**: Create a research team with CrewAI (researcher, writer, editor)
3. **Assignment 3.3**: Implement a data processing agent with PydanticAI
4. **Assignment 3.4**: Reimplement the same agent in all 3 frameworks and compare

---

**Previous Module:** [← Module 2: From Scratch](../module-2-from-scratch/)  
**Next Module:** [Module 4: Advanced & Production Use Cases →](../module-4-advanced/)
