# 📝 Course Assignments

## Overview

This folder contains all hands-on assignments for the Agentic AI course. Complete these assignments to reinforce your learning and build portfolio-worthy projects.

---

## Assignment Structure

Each assignment includes:
- **Objective**: What you'll build/learn
- **Requirements**: Specific features to implement
- **Starter Code**: Template to get started
- **Test Cases**: Validation criteria
- **Bonus Challenges**: Extra credit opportunities

---

## Module 1: Foundations

### Assignment 1.1: Enhanced Calculator Agent
**Objective**: Extend the calculator agent with scientific functions

**Requirements**:
- Add trigonometric functions (sin, cos, tan)
- Add logarithmic functions (log, ln)
- Add statistical functions (mean, median, std)
- Implement unit conversions
- Add error handling for invalid inputs

**Deliverable**: `module-1/calculator_agent_enhanced.py`

---

### Assignment 1.2: Temperature Experiment
**Objective**: Understand how temperature affects LLM outputs

**Requirements**:
- Create experiment with temperatures [0.0, 0.3, 0.7, 1.0]
- Test with 5 different prompts
- Document consistency vs creativity trade-offs
- Create visualization of results

**Deliverable**: `module-1/temperature_experiment.py` + `results.md`

---

### Assignment 1.3: Task Decomposition System
**Objective**: Build a system that breaks down complex tasks

**Requirements**:
- Accept complex task descriptions
- Output hierarchical task breakdown
- Identify dependencies between subtasks
- Estimate effort for each subtask

**Deliverable**: `module-1/task_decomposer.py`

---

## Module 2: From Scratch

### Assignment 2.1: Multi-Provider LLM Client
**Objective**: Add support for additional LLM providers

**Requirements**:
- Add Google Gemini support
- Add local Ollama support
- Implement automatic model routing
- Add cost tracking per provider

**Deliverable**: `module-2/multi_provider_client.py`

---

### Assignment 2.2: Tool Result Caching
**Objective**: Implement caching for tool execution results

**Requirements**:
- Cache tool results with TTL
- Implement cache invalidation
- Add cache statistics
- Support both memory and disk caching

**Deliverable**: `module-2/cached_tool_registry.py`

---

### Assignment 2.3: Task Dependency Graph
**Objective**: Visualize task dependencies

**Requirements**:
- Parse task decomposition output
- Build dependency graph
- Visualize with graphviz or matplotlib
- Identify critical path

**Deliverable**: `module-2/task_graph_visualizer.py`

---

## Module 3: Frameworks

### Assignment 3.1: Customer Support Workflow
**Objective**: Build a customer support agent with LangGraph

**Requirements**:
- Intent classification node
- FAQ retrieval node
- Escalation to human node
- Ticket creation node
- Satisfaction survey node

**Deliverable**: `module-3/customer_support_langgraph.py`

---

### Assignment 3.2: Content Creation Crew
**Objective**: Create a content team with CrewAI

**Requirements**:
- Researcher agent
- Writer agent
- Editor agent
- SEO optimizer agent
- Implement task handoffs

**Deliverable**: `module-3/content_crew.py`

---

### Assignment 3.3: Type-Safe Data Processor
**Objective**: Build a data processing agent with PydanticAI

**Requirements**:
- Define strict input/output schemas
- Implement data validation
- Handle schema violations gracefully
- Generate typed responses

**Deliverable**: `module-3/typed_data_agent.py`

---

## Module 4: Advanced

### Assignment 4.1: Hybrid RAG System
**Objective**: Implement advanced RAG with hybrid search

**Requirements**:
- Keyword search (BM25)
- Semantic search (embeddings)
- Hybrid fusion
- Reranking with cross-encoder
- Query expansion

**Deliverable**: `module-4/hybrid_rag.py`

---

### Assignment 4.2: Hallucination Detector
**Objective**: Build a system to detect hallucinations

**Requirements**:
- Compare response to source documents
- Calculate grounding score
- Identify unsupported claims
- Suggest corrections

**Deliverable**: `module-4/hallucination_detector.py`

---

### Assignment 4.3: Research Agent with Sources
**Objective**: Build autonomous researcher with verification

**Requirements**:
- Multi-source search (web, academic, news)
- Source credibility scoring
- Fact cross-referencing
- Citation generation
- Confidence scoring

**Deliverable**: `module-4/verified_researcher.py`

---

## Module 5: Production

### Assignment 5.1: Circuit Breaker Implementation
**Objective**: Implement production-ready circuit breaker

**Requirements**:
- Three states (closed, open, half-open)
- Configurable thresholds
- Recovery timeout
- Metrics collection
- Unit tests

**Deliverable**: `module-5/circuit_breaker.py`

---

### Assignment 5.2: Guardrails System
**Objective**: Build comprehensive input/output guardrails

**Requirements**:
- PII detection and redaction
- Prompt injection detection
- Content policy enforcement
- Output format validation
- Logging and alerting

**Deliverable**: `module-5/guardrails_system.py`

---

### Assignment 5.3: Agent Test Suite
**Objective**: Create comprehensive test suite

**Requirements**:
- Unit tests for tools
- Integration tests for agent flows
- Mock LLM responses
- Performance benchmarks
- Coverage report

**Deliverable**: `module-5/tests/` directory

---

## Module 6: Interview Prep

### Assignment 6.1: Written Answers
**Objective**: Answer all 30 interview questions

**Requirements**:
- Write detailed answers
- Include code examples
- Add diagrams where helpful
- Cite sources

**Deliverable**: `module-6/interview_answers.md`

---

### Assignment 6.2: Coding Challenges
**Objective**: Complete all coding challenges

**Requirements**:
- Tool registry implementation
- Memory system implementation
- ReAct loop implementation
- All tests passing

**Deliverable**: `module-6/coding_solutions/`

---

### Assignment 6.3: System Design Practice
**Objective**: Practice whiteboard system design

**Requirements**:
- Record yourself designing 3 systems
- Follow REDIC framework
- Discuss trade-offs
- 15-20 minutes each

**Deliverable**: Video recordings or detailed write-ups

---

## Grading Rubric

| Criteria | Weight | Description |
|----------|--------|-------------|
| **Functionality** | 40% | Does it work correctly? |
| **Code Quality** | 25% | Clean, readable, well-documented |
| **Testing** | 15% | Test coverage and quality |
| **Innovation** | 10% | Creative solutions, bonus features |
| **Documentation** | 10% | Clear README, comments |

---

## Submission Guidelines

1. Create a branch for each assignment
2. Include README with setup instructions
3. Add all required deliverables
4. Ensure all tests pass
5. Submit PR for review

---

**Good luck with your assignments! 🚀**
