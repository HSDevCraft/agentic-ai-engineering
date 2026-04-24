# Module 1: Foundations of Agentic AI

## 🎯 Learning Objectives

By the end of this module, you will:
- Understand what AI agents are and how they differ from traditional AI systems
- Master LLM fundamentals: prompting, tokens, temperature, and context windows
- Learn core agent architecture patterns (ReAct, MRKL, Toolformer)
- Implement tool use and function calling
- Build your first functional AI agent

---

## 📚 Topics Covered

### Week 1: Understanding AI Agents & LLMs

1. **Introduction to AI Agents** (`01-what-are-agents/`)
   - Definition and characteristics
   - Agent vs. Chatbot vs. Assistant
   - The agent paradigm shift

2. **LLM Fundamentals** (`02-llm-fundamentals/`)
   - How LLMs work (high-level)
   - Prompting strategies
   - Tokens and context windows
   - Temperature and sampling

3. **Agent Architecture Patterns** (`03-architecture-patterns/`)
   - ReAct (Reasoning + Acting)
   - MRKL (Modular Reasoning, Knowledge, Language)
   - Toolformer approach

4. **Tool Use & Function Calling** (`04-tool-use/`)
   - OpenAI function calling
   - Anthropic tool use
   - Best practices for tool design

5. **First Agent Project** (`05-first-agent/`)
   - Calculator agent with tools
   - Step-by-step implementation

### Week 2: Memory, Planning & Orchestration

6. **Memory Systems** (`06-memory-systems/`)
   - Short-term (conversation) memory
   - Long-term (persistent) memory
   - Memory architectures

7. **Planning & Reasoning** (`07-planning-reasoning/`)
   - Chain-of-thought prompting
   - Tree-of-thought
   - Self-consistency

8. **Task Decomposition** (`08-task-decomposition/`)
   - Breaking complex tasks
   - Hierarchical planning
   - Dynamic replanning

9. **Orchestration Patterns** (`09-orchestration/`)
   - Sequential execution
   - Parallel execution
   - Hierarchical orchestration

10. **Mini-Project: Research Assistant** (`10-research-assistant/`)

---

## 🔑 Key Concepts

### What Makes an Agent "Agentic"?

| Characteristic | Description |
|----------------|-------------|
| **Autonomy** | Can operate independently to achieve goals |
| **Reasoning** | Can think through problems step-by-step |
| **Tool Use** | Can interact with external systems |
| **Memory** | Can remember past interactions |
| **Adaptability** | Can adjust approach based on feedback |

### The Agent Loop

```
┌─────────────────────────────────────────────┐
│                 USER INPUT                   │
└─────────────────┬───────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────┐
│              PERCEIVE/OBSERVE                │
│         (Understand the request)             │
└─────────────────┬───────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────┐
│              REASON/PLAN                     │
│    (Decide what actions to take)             │
└─────────────────┬───────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────┐
│                  ACT                         │
│    (Execute tools, generate response)        │
└─────────────────┬───────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────┐
│              OBSERVE RESULT                  │
│    (Evaluate outcome, update state)          │
└─────────────────┬───────────────────────────┘
                  │
         ┌───────┴───────┐
         │  Goal Met?    │
         └───────┬───────┘
            No   │   Yes
         ┌───────┴───────┐
         │               │
         ▼               ▼
    [Loop Back]    [Return Response]
```

---

## 📁 Module Structure

```
module-1-foundations/
├── README.md
├── 01-what-are-agents/
│   ├── concepts.md
│   └── examples.py
├── 02-llm-fundamentals/
│   ├── concepts.md
│   ├── prompting_basics.py
│   └── token_exploration.py
├── 03-architecture-patterns/
│   ├── concepts.md
│   ├── react_pattern.py
│   └── mrkl_overview.md
├── 04-tool-use/
│   ├── concepts.md
│   ├── openai_functions.py
│   └── anthropic_tools.py
├── 05-first-agent/
│   ├── calculator_agent.py
│   └── exercise.md
├── 06-memory-systems/
│   ├── concepts.md
│   ├── conversation_memory.py
│   └── summary_memory.py
├── 07-planning-reasoning/
│   ├── concepts.md
│   ├── chain_of_thought.py
│   └── tree_of_thought.py
├── 08-task-decomposition/
│   ├── concepts.md
│   └── task_planner.py
├── 09-orchestration/
│   ├── concepts.md
│   └── orchestration_patterns.py
└── 10-research-assistant/
    ├── README.md
    └── research_agent.py
```

---

## ✅ Assignments

1. **Assignment 1.1:** Modify the calculator agent to add scientific operations
2. **Assignment 1.2:** Implement a temperature comparison experiment
3. **Assignment 1.3:** Build a simple task decomposition system
4. **Assignment 1.4:** Create a research assistant that summarizes web content

---

## 📖 Recommended Reading

- [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)
- [Toolformer: Language Models Can Teach Themselves to Use Tools](https://arxiv.org/abs/2302.04761)
- [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903)
- OpenAI Function Calling Documentation
- Anthropic Tool Use Documentation

---

**Next Module:** [Module 2: From Scratch Implementations →](../module-2-from-scratch/)
