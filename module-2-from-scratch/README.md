# Module 2: Building Agents From Scratch

## 🎯 Learning Objectives

By the end of this module, you will:
- Build a complete agent framework from first principles
- Implement core components: LLM wrapper, tool registry, memory systems
- Create a ReAct-style planning loop
- Build multi-agent communication protocols
- Design and implement a supervisor agent pattern

---

## 📚 Module Structure

### Week 3: Core Components

| Day | Topic | File |
|-----|-------|------|
| 1 | LLM Client Abstraction | `01-llm-client/llm_wrapper.py` |
| 2 | Tool Registry System | `02-tool-registry/tool_registry.py` |
| 3 | Vector Memory Store | `03-vector-memory/vector_store.py` |
| 4 | Agent Core | `04-agent-core/base_agent.py` |
| 5 | Integration | `05-integration/complete_agent.py` |

### Week 4: Planning & Multi-Agent

| Day | Topic | File |
|-----|-------|------|
| 1 | ReAct Implementation | `06-react-agent/react_agent.py` |
| 2 | Task Decomposition | `07-task-decomposition/planner.py` |
| 3 | Agent Communication | `08-multi-agent/protocols.py` |
| 4 | Supervisor Pattern | `09-supervisor/supervisor_agent.py` |
| 5 | Mini-Project | `10-debate-system/debate_agents.py` |

---

## 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        YOUR AGENT FRAMEWORK                      │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │  LLM Client  │  │ Tool Registry│  │ Memory Store │          │
│  │   Wrapper    │  │    System    │  │   (Vector)   │          │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘          │
│         │                 │                 │                   │
│         └────────────┬────┴────────────────┘                   │
│                      │                                          │
│              ┌───────▼───────┐                                  │
│              │   Agent Core  │                                  │
│              │  (ReAct Loop) │                                  │
│              └───────┬───────┘                                  │
│                      │                                          │
│         ┌────────────┴────────────┐                            │
│         │                         │                             │
│  ┌──────▼──────┐          ┌──────▼──────┐                      │
│  │   Planner   │          │  Executor   │                      │
│  │  (Decompose)│          │ (Run Tools) │                      │
│  └─────────────┘          └─────────────┘                      │
│                                                                  │
├─────────────────────────────────────────────────────────────────┤
│                     MULTI-AGENT LAYER                           │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐       │
│  │ Agent A  │◄─┤ Agent B  │◄─┤ Agent C  │◄─┤Supervisor│       │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘       │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🔑 Key Concepts

### Why Build From Scratch?

1. **Deep Understanding**: Know exactly how agents work
2. **Customization**: Build exactly what you need
3. **Debugging**: Easier to fix issues you understand
4. **Interview Prep**: Demonstrate fundamental knowledge
5. **Framework Mastery**: Understand what frameworks abstract

### Design Principles

1. **Modularity**: Each component is independent and testable
2. **Abstraction**: Clean interfaces between components
3. **Extensibility**: Easy to add new tools, models, memory types
4. **Observability**: Built-in logging and tracing
5. **Error Handling**: Graceful degradation

---

## 📁 Files in This Module

```
module-2-from-scratch/
├── README.md
├── 01-llm-client/
│   ├── llm_wrapper.py      # Multi-provider LLM abstraction
│   └── test_llm.py
├── 02-tool-registry/
│   ├── tool_registry.py    # Dynamic tool registration
│   └── example_tools.py
├── 03-vector-memory/
│   ├── vector_store.py     # ChromaDB-based vector memory
│   └── embeddings.py
├── 04-agent-core/
│   ├── base_agent.py       # Core agent class
│   └── agent_state.py
├── 05-integration/
│   └── complete_agent.py   # Full integrated agent
├── 06-react-agent/
│   ├── react_agent.py      # ReAct implementation
│   └── react_prompt.py
├── 07-task-decomposition/
│   ├── planner.py          # Task planning
│   └── task_graph.py
├── 08-multi-agent/
│   ├── protocols.py        # Communication protocols
│   └── message_types.py
├── 09-supervisor/
│   └── supervisor_agent.py # Supervisor pattern
└── 10-debate-system/
    ├── debate_agents.py    # Mini-project
    └── README.md
```

---

## ✅ Assignments

1. **Assignment 2.1**: Add support for a new LLM provider (Gemini or local Ollama)
2. **Assignment 2.2**: Implement a caching layer for tool results
3. **Assignment 2.3**: Build a task dependency graph visualizer
4. **Assignment 2.4**: Create a voting-based multi-agent decision system

---

## 🎯 Mini-Project: Multi-Agent Debate System

Build a system where:
- Two agents debate a topic from opposing viewpoints
- A moderator agent manages the debate flow
- A judge agent scores arguments and declares a winner

**Requirements:**
- Implement agent-to-agent communication
- Use the supervisor pattern for the moderator
- Include memory for tracking debate history
- Add structured output for scoring

---

**Previous Module:** [← Module 1: Foundations](../module-1-foundations/)  
**Next Module:** [Module 3: Framework-Based Development →](../module-3-frameworks/)
