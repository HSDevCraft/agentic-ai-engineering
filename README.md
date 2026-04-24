<div align="center">

# 🤖 Agentic AI Engineering

### The Complete Engineering Course: Foundations → Production → Interview-Ready

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Modules](https://img.shields.io/badge/Modules-7-orange)](.)
[![Code Examples](https://img.shields.io/badge/Code%20Examples-50%2B-purple)](.)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

**Build, deploy, and scale production-grade AI agent systems.  
From zero to senior engineer in 12 weeks.**

[Get Started](#-quick-start) · [Course Structure](#-course-structure) · [Tech Stack](#-tech-stack) · [Contribute](CONTRIBUTING.md)

</div>

---

## What You'll Build

| Project | Skills |
|---------|--------|
| 🔬 **Autonomous Research Agent** | ReAct loop, web search, multi-step reasoning |
| 🤝 **Multi-Agent Debate System** | Supervisor-worker, inter-agent communication |
| 📚 **RAG Knowledge Assistant** | Hybrid retrieval, reranking, hallucination control |
| 🛠️ **AI Code Copilot** | Code review, completion, refactoring, testing |
| 🏢 **Enterprise AI Assistant** | Full production system with monitoring, CI/CD |

---

## 📚 Course Structure

```
12 Weeks  ·  150–180 Hours  ·  Beginner → Senior Engineer
```

### Module 1 — Foundations `weeks 1–2`
> Core theory before writing a single line of agent code

- What are AI Agents? ReAct, MRKL, Toolformer patterns
- LLM fundamentals: tokens, temperature, context windows
- Memory systems: short-term vs long-term, 4 memory types
- Tool use and function calling (OpenAI format)
- **Deliverable:** Research assistant with persistent memory

### Module 2 — From Scratch `weeks 3–4`
> Build every component yourself — no frameworks, no magic

- LLM client abstraction (OpenAI + Anthropic unified)
- Tool registry with dynamic registration & schema generation
- ReAct agent loop from scratch
- Multi-agent communication protocol
- **Deliverable:** Custom agent framework core

### Module 3 — Frameworks `weeks 5–6`
> Master the tools used in production teams today

- **LangGraph:** State graphs, conditional routing, checkpointing, human-in-the-loop
- **CrewAI:** Agents, tasks, crews, role-based collaboration
- **PydanticAI:** Type-safe agents, structured outputs, validation
- Framework comparison: when to use each
- **Deliverable:** Same system rebuilt in 3 frameworks + comparison doc

### Module 4 — Advanced Systems `weeks 7–8`
> Production use cases that appear in real engineering interviews

- Autonomous research agent with web search synthesis
- AI Copilot: code completion, review, refactoring, documentation, testing
- Agentic RAG: self-correcting retrieval with confidence scoring
- **Deliverable:** Production-ready research agent + AI copilot

### Module 5 — Production Engineering `weeks 9–10`
> Everything you need to ship and operate agents at scale

- System design patterns: 7 architectures with trade-offs
- Error handling: circuit breakers, fallback chains, retries
- Guardrails: input/output safety, PII redaction & recovery, prompt injection defense
- Rate limiting: token bucket, sliding window, per-user quotas
- Monitoring: structured logs, Prometheus metrics, distributed tracing
- Testing: unit → integration → LLM-as-judge → adversarial
- **Deliverable:** Hardened, deployed, monitored agent system

### Module 6 — Interview Preparation `weeks 11–12`
> Crack senior AI engineer interviews at any company

- System design: 10 canonical questions with full answers
- Production architecture: all 9 design pillars with ASCII diagrams
- Trade-offs deep dive: model selection, RAG vs fine-tuning, caching strategies
- PII redaction & GDPR compliance patterns
- Cheat sheet + 5 timed mock interviews with scoring rubrics
- Coding challenges: live implementation practice
- **Deliverable:** Portfolio + interview-ready system design answers

### Open Source LLMs `bonus`
> Run everything locally, no API key required

- Ollama multi-model routing with task classification
- HuggingFace Transformers + SmolAgents
- vLLM production server with Docker Compose
- Local RAG pipeline (Ollama + ChromaDB + sentence-transformers)
- LoRA fine-tuning for agent-specific tasks

---

## 🗂️ Repository Structure

```
agentic-ai-engineering/
├── README.md                        # This file
├── ROADMAP.md                       # Detailed 12-week daily schedule
├── CHANGELOG.md                     # What's new
├── CONTRIBUTING.md                  # How to contribute
├── LICENSE                          # MIT
├── requirements.txt                 # All Python dependencies
├── .env.example                     # API key template (never commit .env)
│
├── module-1-foundations/            # Core concepts and theory
│   ├── 01-what-are-agents/
│   ├── 02-llm-fundamentals/
│   ├── 03-planning-reasoning/
│   ├── 04-tool-use/
│   ├── 05-first-agent/
│   └── 06-memory-systems/
│
├── module-2-from-scratch/           # Build agents without frameworks
│   ├── 01-llm-client/
│   ├── 02-tool-registry/
│   ├── 03-multi-agent/
│   └── 06-react-agent/
│
├── module-3-frameworks/             # LangGraph, CrewAI, PydanticAI
│   ├── 01-langgraph-basics/
│   ├── 06-crewai-basics/
│   └── 07-pydantic-ai/
│
├── module-4-advanced/               # Production use cases
│   ├── 01-autonomous-research/
│   ├── 02-ai-copilot/
│   └── 03-agentic-rag/
│
├── module-5-production/             # Deployment and operations
│   ├── 01-system-design/            # 7 architectural patterns
│   ├── 02-error-handling/           # Circuit breakers, fallbacks
│   ├── 03-guardrails/               # Safety + PII protection
│   ├── 04-monitoring/               # Observability stack
│   ├── 04-rate-limiting/            # Quota management
│   └── 05-testing/                  # Full testing pyramid
│
├── module-6-interview-prep/         # Interview preparation
│   ├── 01-concepts/                 # Theory Q&A
│   ├── 02-system-design/            # 10 canonical designs + guides
│   └── 03-coding/                   # Live coding challenges
│
├── module-open-source-llms/         # Local + open source models
│   ├── 01-ollama-agents/
│   ├── 02-huggingface-agents/
│   ├── 03-vllm-production/
│   ├── 04-local-rag/
│   ├── 05-model-comparison/
│   └── 06-fine-tuning-agents/
│
├── capstone-project/                # Autonomous Enterprise AI Assistant
│   └── src/
│
├── assignments/                     # Hands-on exercises
└── resources/                       # Additional reading
```

---

## 🚀 Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/agentic-ai-engineering.git
cd agentic-ai-engineering

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure API keys
cp .env.example .env
# Open .env and add your keys (OpenAI, Anthropic, etc.)

# 5. Run your first agent
python module-1-foundations/05-first-agent/first_agent.py
```

> **No API keys?** Start with the Open Source LLMs module using [Ollama](https://ollama.ai) (runs 100% locally, free).

```bash
# Local alternative — no API key needed
ollama pull llama3.1
python module-open-source-llms/01-ollama-agents/ollama_multi_model.py
```

---

## 💻 Tech Stack

| Category | Technologies |
|----------|--------------|
| **Language** | Python 3.10+ |
| **LLM Providers** | OpenAI (GPT-4o), Anthropic (Claude), Ollama (local) |
| **Agentic Frameworks** | LangGraph, CrewAI, PydanticAI |
| **Open Source LLMs** | Llama 3.1, Qwen, Mistral via Ollama + vLLM |
| **Vector Databases** | ChromaDB (local), Pinecone (cloud), OpenSearch |
| **API Layer** | FastAPI + Uvicorn |
| **Deployment** | Docker, Docker Compose, AWS ECS/Fargate |
| **Monitoring** | Prometheus, Grafana, LangSmith, Jaeger |
| **Testing** | pytest, LLM-as-judge, golden datasets |

---

## 📋 Prerequisites

| Requirement | Level |
|-------------|-------|
| Python | Comfortable writing functions and classes |
| APIs / HTTP | Know what a REST API is |
| Git | Basic clone / commit / push |
| LLMs | Helpful but not required — we start from basics |

---

## 🏆 Capstone Project

**Autonomous Enterprise AI Assistant**

A fully production-deployed multi-agent system:

```
Slack / Web UI
      ↓
API Gateway (auth, rate limiting, PII redaction)
      ↓
Intent Classifier → Q&A Agent | Task Agent | Chat Agent
      ↓
Hybrid RAG (Pinecone + Elasticsearch)  ·  Tool Layer  ·  Memory
      ↓
Monitoring (Prometheus + Grafana)  ·  Audit Logs  ·  CI/CD
```

Features: RAG, multi-agent routing, guardrails, observability, Docker deployment, blue-green CI/CD.
Estimated cost at 500 users: **~$547/month**.

---

## 📖 How to Use This Course

1. **Read the weekly roadmap** — `ROADMAP.md` has a day-by-day plan
2. **Run every code example** — reading alone won't build the skill
3. **Complete assignments** before moving to the next module
4. **Don't skip Module 2** — building from scratch makes frameworks click
5. **Use the interview prep** as ongoing practice, not just at the end

---

## 🤝 Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) first.

- 🐛 **Found a bug?** [Open a bug report](.github/ISSUE_TEMPLATE/bug_report.md)
- 💡 **Have an idea?** [Open a feature request](.github/ISSUE_TEMPLATE/feature_request.md)
- ✏️ **Small fix?** Open a PR directly

---

## 📄 License

MIT — see [LICENSE](LICENSE). Free to use, fork, and build on.

---

<div align="center">

**⭐ Star this repo if it's helping you — it helps others find it too.**

Built for engineers who want to build AI systems that actually work in production.

</div>
