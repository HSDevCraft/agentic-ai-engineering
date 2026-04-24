# Module 6.2: AI Agent System Design Interview Prep

Complete preparation for system design interviews focused on AI agents,
LLM architectures, RAG pipelines, and production ML systems.

---

## 📁 Files in This Folder

### 📖 Guides & References
| File | Description |
|------|-------------|
| `SYSTEM_DESIGN_GUIDE.md` | **Start here.** Full concepts: memory, tools, RAG, guardrails, scaling, monitoring, 10 canonical Q&A |
| `TRADEOFFS_DEEP_DIVE.md` | Deep-dive on every major trade-off with decision frameworks + interview phrasing |
| `CHEAT_SHEET.md` | 1-page quick reference — print this for mock interviews |
| `MOCK_INTERVIEWS.md` | 5 timed mock interviews with strong answers + self-scoring rubrics |

### 🏗️ Production Architecture (NEW)
| File | Description |
|------|-------------|
| `PRODUCTION_ARCHITECTURE_PART1.md` | Core architecture, GenAI components, Agentic AI design with ASCII diagrams |
| `PRODUCTION_ARCHITECTURE_PART2.md` | Data layer, scalability, reliability, cost optimization, deployment, example use case |

### 💻 Code Implementations
| File | Description |
|------|-------------|
| `system_design_examples.py` | ASCII architecture diagrams + trade-off matrix for 5 production designs |
| `design_implementations.py` | Runnable Python: circuit breaker, cache, cascade, evaluation harness |
| `production_patterns.py` | Complete implementations of RAG pipeline, hybrid retrieval, guardrails, memory system, cost tracker |
| `pii_redaction.py` | **NEW:** Production-grade PII detection, redaction, recovery, audit logging with 5 runnable demos |

### 🔐 Privacy & Compliance
| File | Description |
|------|-------------|
| `PII_REDACTION_GUIDE.md` | **NEW:** Complete guide on redacting PIIs at input and recovering at output, GDPR compliance |

---

## 🗺️ Recommended Study Path

### Week 1 — Foundations (2-3 hours)
1. Read `SYSTEM_DESIGN_GUIDE.md` sections 1-7 (agent loop through guardrails)
2. Run `design_implementations.py` — see the patterns working
3. Read `CHEAT_SHEET.md` — memorise the tables

### Week 2 — Advanced Patterns (2-3 hours)
1. Read `SYSTEM_DESIGN_GUIDE.md` sections 8-13 (scalability through deployment)
2. Read `TRADEOFFS_DEEP_DIVE.md` — understand every trade-off deeply
3. Study the 10 canonical designs (Section 14 in the guide)

### Week 3 — Practice (3-4 hours)
1. Do all 5 mock interviews in `MOCK_INTERVIEWS.md` — timed
2. Score yourself honestly after each one
3. Re-read `CHEAT_SHEET.md` for areas where you scored < 3
4. Do the mock interviews again

### Day Before Interview
1. Review `CHEAT_SHEET.md` (20 min)
2. Do 1 mock interview cold (15 min)
3. Review the "Common Failure Patterns" table

---

## 🎯 What Interviewers Actually Test

```
JUNIOR ENGINEERS
  → Can you design a working architecture?
  → Do you know what a vector DB is?
  → Can you reason about basic trade-offs?

MID-LEVEL ENGINEERS
  → Can you choose the right model/storage for the use case?
  → Do you understand RAG, memory, tool calling deeply?
  → Can you describe failure modes?

SENIOR ENGINEERS
  → Do you quantify trade-offs (cost numbers, latency budgets)?
  → Do you proactively address monitoring, testing, safety?
  → Can you reason about operational concerns at scale?
  → Do you know when NOT to use complex architectures?

STAFF/PRINCIPAL
  → System-level thinking: how does this fit the org's tech strategy?
  → Do you anticipate 2nd and 3rd order effects?
  → Can you evaluate build vs buy decisions rigorously?
```

---

## 🔑 The 10 Most Important Concepts

Ranked by interview frequency:

1. **RAG Pipeline** — ingestion, chunking, hybrid retrieval, reranking, generation
2. **Model Selection** — cascade strategy, cost vs quality, when to use each model
3. **Agent Memory** — 4 types, when to use each, context window management
4. **Multi-Agent Patterns** — supervisor/worker, fan-out/fan-in, when NOT to use
5. **Guardrails** — input/output, prompt injection, PII, hallucination detection
6. **Scalability** — circuit breaker, fallback chain, queue, horizontal scaling
7. **Cost Optimisation** — token budget, caching, cascade, prompt compression
8. **Monitoring** — golden signals, AI-specific metrics, distributed tracing
9. **Evaluation** — testing pyramid, LLM-as-judge, regression testing, adversarial
10. **Human-in-the-Loop** — when required, risk tiers, approval gates

---

## 💬 Top 5 Phrases to Use

> These signal senior thinking:

- *"I'd use a model cascade — cheap model first, escalate only if confidence is low. Saves ~75% cost."*
- *"The main failure mode here is silent degradation — the model responds but gives wrong answers. I'd detect this with a golden dataset run nightly."*
- *"I'd implement hybrid retrieval — dense for semantic meaning, BM25 for exact product IDs and codes. Merged with RRF."*
- *"For this action I'd put a human-in-the-loop gate — it's irreversible and the cost of a mistake is high."*
- *"I'd use LangGraph here because we need checkpointing — if the agent crashes mid-research, we resume from the last checkpoint, not from scratch."*

---

## ❓ Question Bank by Company Type

### Startup / Seed-Stage
- "Design a chatbot for our SaaS product from scratch"
- "How would you add AI to our customer support?"
- "Design the simplest agent that could replace our manual data processing"

### Scale-up / Series B+
- "Design a RAG system for our 500K document knowledge base"
- "How do we make our agent reliable enough for production?"
- "Design a monitoring system for our AI pipeline"

### Big Tech / FAANG
- "Design a multi-agent system that can autonomously research and answer complex questions"
- "How would you evaluate and A/B test LLM-based features at scale?"
- "Design the architecture for a code review AI that handles 10,000 PRs/day"
- "How do you prevent a language model from leaking PII?"

### AI-First Companies (Anthropic, OpenAI, etc.)
- "Design an evaluation framework for a general-purpose agent"
- "How do you prevent prompt injection at scale?"
- "Design a multi-agent debate system for factual accuracy"
- "What's your approach to AI safety in a production agent?"

---

## 📊 Self-Assessment Progress Tracker

Copy this into your notes and fill in after each study session:

```
DATE: ____________

RAG Pipeline                [ ] Novice  [ ] Familiar  [ ] Confident  [ ] Expert
Model Selection             [ ] Novice  [ ] Familiar  [ ] Confident  [ ] Expert
Agent Memory                [ ] Novice  [ ] Familiar  [ ] Confident  [ ] Expert
Multi-Agent Patterns        [ ] Novice  [ ] Familiar  [ ] Confident  [ ] Expert
Guardrails                  [ ] Novice  [ ] Familiar  [ ] Confident  [ ] Expert
Scalability/Reliability     [ ] Novice  [ ] Familiar  [ ] Confident  [ ] Expert
Cost Optimisation           [ ] Novice  [ ] Familiar  [ ] Confident  [ ] Expert
Monitoring                  [ ] Novice  [ ] Familiar  [ ] Confident  [ ] Expert
Evaluation/Testing          [ ] Novice  [ ] Familiar  [ ] Confident  [ ] Expert
Human-in-the-Loop           [ ] Novice  [ ] Familiar  [ ] Confident  [ ] Expert

Mock Interview Score: ____ / 10

Areas to improve this week:
1. ___________________________
2. ___________________________
```
