# Changelog

All notable changes to **Agentic AI Engineering** are documented here.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [Unreleased]

### Added
- PII Redaction & Recovery system with audit logging (`module-6-interview-prep/02-system-design/pii_redaction.py`)
- Production architecture docs covering all 9 design pillars (`PRODUCTION_ARCHITECTURE_PART1.md`, `PRODUCTION_ARCHITECTURE_PART2.md`)
- Production patterns implementation: RAG pipeline, model cascade, multi-layer cache, circuit breaker (`production_patterns.py`)
- Complete system design interview guide with 10 canonical questions (`SYSTEM_DESIGN_GUIDE.md`)
- Trade-offs deep dive with decision frameworks (`TRADEOFFS_DEEP_DIVE.md`)
- Mock interview scenarios with self-scoring rubrics (`MOCK_INTERVIEWS.md`)

---

## [1.0.0] - 2024-01-01

### Added

**Module 1 — Foundations**
- What are AI Agents? Core concepts and theory
- LLM fundamentals: prompting, tokens, temperature
- Agent architecture patterns: ReAct, MRKL, Toolformer
- Tool use and function calling basics
- First agent: calculator agent with tool use
- Memory systems: short-term vs long-term

**Module 2 — From Scratch**
- LLM client wrapper (OpenAI/Anthropic abstraction)
- Tool registry system with dynamic registration
- Multi-agent communication protocol
- ReAct agent loop from scratch

**Module 3 — Frameworks**
- LangGraph: nodes, edges, state, checkpointing, human-in-the-loop
- CrewAI: agents, tasks, crews, custom tools
- PydanticAI: type-safe agents, structured outputs

**Module 4 — Advanced Systems**
- Autonomous research agent with web search
- AI copilot with code completion, review, explanation
- Agentic RAG with self-correction

**Module 5 — Production**
- System design patterns: 7 architectural patterns
- Error handling: retries, fallbacks, graceful degradation
- Guardrails: input/output safety, prompt injection defence
- Rate limiting: token bucket, sliding window, per-user quotas
- Monitoring: structured logging, Prometheus metrics, distributed tracing
- Testing: unit, integration, LLM-as-judge, adversarial tests

**Module 6 — Interview Prep**
- Concept questions with answers
- System design guide: 10 canonical questions
- Coding challenges
- Cheat sheet and mock interviews

**Open Source LLMs Module**
- Ollama multi-model routing
- HuggingFace Transformers agents
- vLLM production server setup
- Local RAG pipeline
- Model comparison and routing
- LoRA fine-tuning for agent tasks

**Capstone Project**
- Autonomous Enterprise AI Assistant
- Multi-agent architecture with RAG, monitoring, deployment

---

## How to Read This

- `Added` — new features / modules / examples
- `Changed` — changes to existing content
- `Fixed` — bug fixes in code examples
- `Removed` — content removed
- `Deprecated` — content that will be removed
