"""
Module 6.2: System Design Examples for AI Agent Interviews
===========================================================

Common system design questions and worked solutions:

1. Customer Support Agent System
2. RAG-Based Knowledge Base
3. Multi-Agent Research Pipeline
4. Real-Time Code Review Agent
5. Autonomous Monitoring Agent

Each includes: architecture diagram (ASCII), key decisions,
scalability analysis, and cost estimation.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from enum import Enum


# =============================================================================
# DESIGN 1: Customer Support Agent System
# =============================================================================

DESIGN_1 = """
╔══════════════════════════════════════════════════════════════╗
║          CUSTOMER SUPPORT AGENT SYSTEM                       ║
╚══════════════════════════════════════════════════════════════╝

REQUIREMENTS (given in interview):
  • Handle 10,000 support tickets/day
  • <5s response time for 95th percentile
  • Multi-channel: email, chat, voice
  • Escalate complex issues to humans
  • Learn from resolved tickets

ARCHITECTURE:
┌─────────────────────────────────────────────────────────┐
│                    API GATEWAY                           │
│              (rate limiting, auth, routing)              │
└────────────────┬────────────────────────────────────────┘
                 │
    ┌────────────▼────────────┐
    │    MESSAGE QUEUE        │ ← decouple ingestion from processing
    │  (Redis / SQS / Kafka)  │   burst handling, retry on failure
    └────────────┬────────────┘
                 │
    ┌────────────▼────────────────────────────────────────┐
    │              TICKET CLASSIFIER                       │
    │  gpt-4o-mini (cheap, fast)                          │
    │  Outputs: category, urgency, language, sentiment     │
    └──────────┬──────────────────────────────────────────┘
               │
    ┌──────────▼──────────────────────────────────────────┐
    │                   ROUTER                             │
    │  simple FAQ   → RAG Agent (llama3.1 local)          │
    │  billing      → Billing Specialist Agent             │
    │  technical    → Tech Support Agent + RAG             │
    │  escalation   → Human Queue (PagerDuty)              │
    └──────────┬──────────────────────────────────────────┘
               │
    ┌──────────▼──────────────────────────────────────────┐
    │           SPECIALIST AGENTS (pool)                   │
    │                                                       │
    │  ┌──────────────────┐  ┌──────────────────────┐     │
    │  │  RAG Agent       │  │  Action Agent         │     │
    │  │  • Vector search │  │  • API calls          │     │
    │  │  • KB lookup     │  │  • Refunds/updates    │     │
    │  │  • FAQ match     │  │  • Account changes    │     │
    │  └──────────────────┘  └──────────────────────┘     │
    └──────────┬──────────────────────────────────────────┘
               │
    ┌──────────▼──────────────────────────────────────────┐
    │              RESPONSE PIPELINE                       │
    │  1. Guardrails check (PII, toxicity)                │
    │  2. Quality score (confidence threshold)            │
    │  3. Human review queue if score < 0.7               │
    │  4. Send + log to feedback DB                       │
    └─────────────────────────────────────────────────────┘

KEY DESIGN DECISIONS:
  1. Why queue?        Absorbs traffic spikes; retry on LLM failure
  2. Why classify first? Cheap model saves 10x cost vs always using GPT-4
  3. Why local LLM for FAQ? Privacy + speed; FAQ answers rarely need GPT-4
  4. Why guardrails?   SLA compliance; PII leakage liability

SCALABILITY:
  • Stateless agents → horizontal pod autoscaling (K8s)
  • Queue depth → auto-scale worker count
  • Vector DB → Pinecone/Weaviate cluster for RAG
  • LLM calls → connection pool + retry with exponential backoff

COST ESTIMATE (10K tickets/day):
  • Classifier:    10K × 500 tokens × $0.00015/1K = $0.75/day
  • RAG Agent:     7K  × 2K   tokens × $0.00015/1K = $2.10/day
  • Action Agent:  2K  × 3K   tokens × $0.005/1K  = $30/day
  • Total API:     ~$33/day = ~$1,000/month
  • Savings vs all-GPT4: 80% cost reduction

MONITORING KPIs:
  • Resolution rate (target >80% automated)
  • CSAT score per channel
  • Escalation rate (target <15%)
  • P95 response time (<5s)
  • Cost per ticket ($0.1 target)
"""


# =============================================================================
# DESIGN 2: RAG-Based Enterprise Knowledge Base
# =============================================================================

DESIGN_2 = """
╔══════════════════════════════════════════════════════════════╗
║          ENTERPRISE RAG KNOWLEDGE BASE                       ║
╚══════════════════════════════════════════════════════════════╝

REQUIREMENTS:
  • 5M internal documents (PDFs, Confluence, Slack, Jira)
  • 500 concurrent users
  • Answers must cite sources
  • Access control (user sees only permitted docs)
  • Freshness: documents indexed within 30 mins

ARCHITECTURE:
┌─────────────────────────────────────────────────────────────┐
│                   INGESTION PIPELINE                         │
│                                                              │
│  Data Sources → Connector → Chunker → Embedder → Index      │
│  (S3/GDrive)    (crawlers)  (512tok)  (ada-002)  (Pinecone) │
│                                      (batch 100)             │
│                                                              │
│  Incremental sync: webhook/polling → delta updates only     │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                   QUERY PIPELINE                             │
│                                                              │
│  User Query                                                  │
│      │                                                       │
│      ▼                                                       │
│  [Query Rewriter]  ← expand, correct, add synonyms          │
│      │              (gpt-4o-mini)                            │
│      ▼                                                       │
│  [Hybrid Retriever]                                          │
│   ├─ Dense: vector similarity (top-20)                      │
│   └─ Sparse: BM25 keyword (top-20)                          │
│      │         RRF merge → top-10                            │
│      ▼                                                       │
│  [Access Filter]  ← remove docs user can't see              │
│      │              (RBAC from LDAP/Okta)                    │
│      ▼                                                       │
│  [Reranker]       ← cross-encoder, top-5 most relevant      │
│      │              (bge-reranker-v2)                        │
│      ▼                                                       │
│  [Generator]      ← GPT-4o with retrieved context           │
│      │              + citations + confidence score           │
│      ▼                                                       │
│  [Response + Sources]                                        │
└─────────────────────────────────────────────────────────────┘

CHUNKING STRATEGY:
  • Semantic chunking (split at paragraph boundaries)
  • Chunk size: 512 tokens, overlap: 64 tokens
  • Metadata: source, author, date, access_level, doc_type
  • Parent-child: store full section + smaller retrieval chunks

EMBEDDING CHOICES:
  Option A: OpenAI ada-002  ($0.0001/1K) — easy, cloud
  Option B: BGE-large local (free)        — private, needs GPU
  Option C: Cohere embed-v3 ($0.0001/1K) — multilingual

ACCESS CONTROL PATTERN:
  1. Embed user's group memberships in metadata filter
  2. Apply WHERE clause: metadata.access_groups in user.groups
  3. Never expose doc content before ACL check

FRESHNESS STRATEGY:
  • Webhook from Confluence/GDrive on doc change
  • Re-embed only changed chunks (hash comparison)
  • Soft-delete old version, insert new version atomically

LATENCY BUDGET (target <3s):
  Query rewrite:  200ms
  Retrieval:      300ms
  Rerank:         200ms
  Generation:    1500ms
  Overhead:       300ms
  Total:         2500ms  ✓

SCALE:
  • 5M docs × 5 chunks avg × 768 dim = 19.2B float32 = ~75 GB
  • Pinecone p2 pod: handles 1M vectors, 500 QPS
  • Need ~5 pods + 2x for HA = 10 pods
  • Cost: ~$5,000/month at production scale
"""


# =============================================================================
# DESIGN 3: Multi-Agent Research Pipeline
# =============================================================================

DESIGN_3 = """
╔══════════════════════════════════════════════════════════════╗
║          MULTI-AGENT RESEARCH PIPELINE                       ║
╚══════════════════════════════════════════════════════════════╝

REQUIREMENTS:
  • Given a topic, produce a comprehensive research report
  • Use multiple sources (web, academic, news, internal)
  • Verify facts across sources (reduce hallucinations)
  • Complete in <5 minutes for most topics

ARCHITECTURE (LangGraph-based):
┌─────────────────────────────────────────────────────────────┐
│                  ORCHESTRATOR NODE                           │
│  • Receives topic + depth level (quick/standard/deep)       │
│  • Decomposes into sub-questions (3-8)                      │
│  • Assigns sub-questions to parallel search agents         │
│  • Aggregates + synthesises final report                    │
└────────────────────┬────────────────────────────────────────┘
                     │ fan-out
         ┌───────────┼────────────────┐
         │           │                │
    ┌────▼────┐ ┌────▼────┐   ┌──────▼────┐
    │  WEB    │ │ACADEMIC │   │  NEWS     │
    │ AGENT   │ │ AGENT   │   │  AGENT    │
    │ Tavily/ │ │arXiv/   │   │NewsAPI/   │
    │ SerpAPI │ │Semantic │   │GNews      │
    └────┬────┘ └────┬────┘   └──────┬────┘
         │           │                │
         └───────────┼────────────────┘
                     │ fan-in
    ┌────────────────▼────────────────────────────────────────┐
    │              FACT VERIFIER NODE                          │
    │  • Cross-reference claims across sources               │
    │  • Flag contradictions                                  │
    │  • Score credibility per source                        │
    │  • Mark verified vs unverified claims                  │
    └────────────────┬────────────────────────────────────────┘
                     │
    ┌────────────────▼────────────────────────────────────────┐
    │              WRITER NODE                                │
    │  • Structure findings into report sections             │
    │  • Add citations inline                                │
    │  • Generate executive summary                         │
    │  • Output: Markdown with source bibliography           │
    └────────────────┬────────────────────────────────────────┘
                     │
    ┌────────────────▼────────────────────────────────────────┐
    │              REVIEWER NODE (optional)                   │
    │  • Check for gaps / unanswered sub-questions           │
    │  • Route back to search if confidence low (<0.7)       │
    │  • Approve if complete → END                           │
    └─────────────────────────────────────────────────────────┘

STATE MACHINE (LangGraph):
  START → orchestrate → [search_web, search_academic, search_news]
        → verify → write → review
        → (if gaps) → search_web → verify → write → review
        → END

KEY DESIGN DECISIONS:
  1. Parallel search:  3x faster than sequential
  2. Fact verification: reduces hallucination by 40-60%
  3. LangGraph checkpoints: resume if agent crashes
  4. Max 3 review loops: prevents infinite recursion

TOOL STACK:
  Orchestrator:  GPT-4o (complex planning)
  Search agents: GPT-4o-mini (cheaper, web search)
  Writer:        GPT-4o (quality matters for output)
  Reviewer:      GPT-4o-mini (binary yes/no decision)

COST PER REPORT:
  Orchestrator:  1K   tokens × $0.005  = $0.005
  3× Search:     5K   tokens × $0.00015 = $0.002
  Verifier:      3K   tokens × $0.005  = $0.015
  Writer:        8K   tokens × $0.005  = $0.040
  Reviewer:      1K   tokens × $0.00015 = $0.00015
  Total:         ≈ $0.065 per report    ← very affordable
"""


# =============================================================================
# DESIGN 4: Real-Time Code Review Agent
# =============================================================================

DESIGN_4 = """
╔══════════════════════════════════════════════════════════════╗
║          REAL-TIME CODE REVIEW AGENT                         ║
╚══════════════════════════════════════════════════════════════╝

REQUIREMENTS:
  • Review every PR automatically in <2 minutes
  • Comment on specific lines (like a human reviewer)
  • Detect: bugs, security, style, perf, test coverage
  • Learn from accepted/rejected suggestions (RLHF-lite)
  • Integrate with GitHub/GitLab

ARCHITECTURE:
  GitHub PR Event
       │  (webhook)
       ▼
  ┌────────────────────────────────────────────────────────┐
  │              EVENT PROCESSOR                           │
  │  • Fetch diff (files changed, added, deleted)         │
  │  • Extract: language, PR description, linked issues   │
  │  • Build review context window                        │
  └──────────────────┬─────────────────────────────────────┘
                     │
  ┌──────────────────▼─────────────────────────────────────┐
  │              CONTEXT ENRICHER                          │
  │  • Pull related files (imports, called functions)     │
  │  • Fetch test files for changed code                  │
  │  • Load project coding standards (from repo .config)  │
  │  • Check CVE database for known vulnerabilities       │
  └──────────────────┬─────────────────────────────────────┘
                     │
  ┌──────────────────▼─────────────────────────────────────┐
  │           PARALLEL ANALYSIS AGENTS                     │
  │                                                        │
  │  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ │
  │  │ Security │ │  Logic   │ │  Style   │ │  Tests   │ │
  │  │  Agent   │ │  Agent   │ │  Agent   │ │  Agent   │ │
  │  │ OWASP/   │ │ bug/edge │ │ lint/   │ │coverage/ │ │
  │  │ injection│ │  cases   │ │ naming  │ │assertions│ │
  │  └────┬─────┘ └────┬─────┘ └────┬─────┘ └────┬─────┘ │
  └───────┼────────────┼─────────────┼─────────────┼───────┘
          │            │             │             │
  ┌───────▼────────────▼─────────────▼─────────────▼───────┐
  │              AGGREGATOR                                 │
  │  • Deduplicate overlapping comments                    │
  │  • Priority sort (critical > high > medium > low)     │
  │  • Rate limit: max 20 inline comments per PR          │
  │  • Generate PR-level summary                          │
  └──────────────────┬─────────────────────────────────────┘
                     │
  ┌──────────────────▼─────────────────────────────────────┐
  │              GITHUB COMMENTER                          │
  │  • Post review via GitHub API                         │
  │  • Inline comments with suggested fixes               │
  │  • Approve / Request changes / Comment only           │
  └────────────────────────────────────────────────────────┘

DIFF CHUNKING STRATEGY:
  • Process each file independently (parallel)
  • For large files (>500 lines): sliding window with 50-line overlap
  • Always include: function signatures, class definitions as context
  • Max context per agent call: 8K tokens

LEARNING LOOP:
  1. Log every comment + developer response (accepted/dismissed)
  2. Fine-tune system prompt based on dismiss patterns
  3. Update confidence thresholds per rule category
  4. Weekly eval on held-out PRs to detect regression

LATENCY OPTIMISATION:
  • Stream diff file-by-file as webhook arrives (don't wait for full PR)
  • Parallel agents reduce wall time by 4x
  • Cache embedding of project standards (rarely changes)
  • Pre-warm agent containers in K8s

COST PER PR (avg 200-line diff):
  Context prep:  2K tokens  × $0.00015 = $0.0003
  4× agents:     3K tokens  × $0.005   = $0.015 each = $0.06
  Aggregator:    1K tokens  × $0.005   = $0.005
  Total:         ≈ $0.065 per PR
  At 1000 PRs/day: $65/day = $2K/month
"""


# =============================================================================
# DESIGN 5: Autonomous Monitoring Agent
# =============================================================================

DESIGN_5 = """
╔══════════════════════════════════════════════════════════════╗
║          AUTONOMOUS MONITORING AGENT                         ║
╚══════════════════════════════════════════════════════════════╝

REQUIREMENTS:
  • Monitor 200 microservices, 50K metrics/minute
  • Detect anomalies and correlate root causes
  • Auto-remediate known issues (restart, scale, rollback)
  • Alert humans for unknown issues
  • Reduce MTTR from 45min → <5min

ARCHITECTURE:
  Metrics (Prometheus) + Logs (Loki) + Traces (Jaeger)
       │
       ▼
  ┌────────────────────────────────────────────────────────┐
  │           ANOMALY DETECTOR                             │
  │  • Statistical: Z-score, IQR on rolling window        │
  │  • ML: Isolation Forest for multivariate anomalies    │
  │  • Threshold: hard limits (error_rate > 5%)           │
  │  Triggers alert event → queue                         │
  └──────────────────┬─────────────────────────────────────┘
                     │
  ┌──────────────────▼─────────────────────────────────────┐
  │           INCIDENT AGENT                               │
  │  Tools available:                                      │
  │  • query_metrics(service, timerange, metric)          │
  │  • get_logs(service, timerange, level)                │
  │  • get_recent_deployments(service)                    │
  │  • get_dependency_graph(service)                      │
  │  • get_runbooks(incident_type)                        │
  │                                                        │
  │  ReAct loop:                                           │
  │   1. Observe: what services are affected?             │
  │   2. Think: what changed recently? (deploys, config)  │
  │   3. Act: query related services for correlation      │
  │   4. Hypothesis: likely root cause with confidence    │
  └──────────────────┬─────────────────────────────────────┘
                     │
  ┌──────────────────▼─────────────────────────────────────┐
  │           DECISION GATE                                │
  │                                                        │
  │  Known runbook + confidence > 0.85?                   │
  │      YES → AUTO-REMEDIATE                             │
  │      NO  → ESCALATE TO HUMAN                          │
  │                                                        │
  │  Auto-remediation actions (require runbook match):    │
  │  • kubectl rollout undo (bad deploy detected)         │
  │  • kubectl scale deployment --replicas (high load)    │
  │  • Clear cache (cache corruption pattern)             │
  │  • Restart pod (OOM kill pattern)                     │
  └──────────────────┬─────────────────────────────────────┘
                     │
  ┌──────────────────▼─────────────────────────────────────┐
  │           INCIDENT REPORT                              │
  │  • Root cause analysis                                │
  │  • Timeline of events                                 │
  │  • Actions taken / recommended                       │
  │  • Slack/PagerDuty notification                      │
  │  • Stored in incident DB for learning                 │
  └────────────────────────────────────────────────────────┘

SAFETY CONSTRAINTS:
  • Agent CANNOT delete data or drop databases
  • Destructive actions require human confirmation
  • All auto-remediation logged with git-style audit trail
  • Confidence threshold configurable per action type
  • Kill switch: disable all auto-remediation instantly

HUMAN-IN-LOOP THRESHOLDS:
  Restart pod:           auto if confidence > 0.8
  Scale up:             auto if confidence > 0.7
  Rollback deployment:  auto if confidence > 0.9
  Any data mutation:    always human approval
  Unknown pattern:      always human escalation

FEEDBACK LOOP:
  • Log: hypothesis → action → outcome
  • Train anomaly detector on confirmed incidents
  • Update runbook confidence based on success/failure
  • Weekly review of auto-remediation decisions
"""


# =============================================================================
# Interview Answer Templates
# =============================================================================

INTERVIEW_FRAMEWORK = """
SYSTEM DESIGN ANSWER FRAMEWORK (5 minutes)
==========================================

1. CLARIFY REQUIREMENTS (30s)
   • Scale: users/day, requests/second, data volume
   • Latency: acceptable response time
   • Consistency vs availability tradeoffs
   • Budget constraints
   • Privacy requirements

2. HIGH-LEVEL ARCHITECTURE (60s)
   • Draw the main components
   • Show data flow (ingestion → processing → output)
   • Identify the critical path

3. COMPONENT DEEP-DIVES (120s)
   • LLM choice and why (cost, quality, latency)
   • Data storage (vector DB, SQL, cache)
   • Queue/streaming for async work
   • Caching strategy

4. TRADE-OFFS (60s)
   • Cost vs quality (cheap model vs GPT-4)
   • Latency vs accuracy (streaming vs wait)
   • Privacy vs capability (local vs cloud LLM)

5. SCALE & FAILURE HANDLING (30s)
   • How it handles 10x traffic
   • Failure modes and mitigations
   • Monitoring KPIs

COMMON INTERVIEWER FOLLOW-UPS:
  • "How would you reduce cost by 50%?"   → Cheaper models, caching, batching
  • "How would you handle 100x scale?"    → Horizontal scaling, queue depth
  • "What if the LLM is down?"           → Fallback chain, circuit breaker
  • "How do you prevent hallucinations?" → RAG, fact verification, confidence gates
  • "How do you evaluate quality?"       → LLM-as-judge, golden datasets, A/B tests
"""


# =============================================================================
# Key Trade-Off Decision Matrix
# =============================================================================

TRADEOFF_MATRIX = {
    "model_selection": {
        "question": "Which LLM should I use?",
        "decision_matrix": [
            {"option": "GPT-4o",          "use_when": "Highest quality needed, budget not constrained"},
            {"option": "GPT-4o-mini",     "use_when": "Good quality, cost-sensitive (10x cheaper)"},
            {"option": "Claude 3 Haiku",  "use_when": "Long context needed (200K), cheap"},
            {"option": "Llama 3.1 8B",   "use_when": "Privacy required OR zero marginal cost"},
            {"option": "Phi-3 Mini",      "use_when": "Edge deployment, very low latency"},
        ],
    },
    "vector_database": {
        "question": "Which vector DB?",
        "decision_matrix": [
            {"option": "Pinecone",   "use_when": "Managed, production, easy scaling"},
            {"option": "Weaviate",   "use_when": "Self-hosted, rich filtering, GraphQL"},
            {"option": "ChromaDB",   "use_when": "Local dev, prototyping, small scale"},
            {"option": "pgvector",   "use_when": "Already using PostgreSQL, simple needs"},
            {"option": "Qdrant",     "use_when": "High performance, Rust-based, self-hosted"},
        ],
    },
    "agent_framework": {
        "question": "Which agent framework?",
        "decision_matrix": [
            {"option": "LangGraph",  "use_when": "Complex stateful workflows, cycles, checkpointing"},
            {"option": "CrewAI",     "use_when": "Multi-agent teams, role-based, quick prototyping"},
            {"option": "LangChain",  "use_when": "Simple chains, many integrations, ecosystem"},
            {"option": "SmolAgents", "use_when": "Code-generating agents, HF-first, lightweight"},
            {"option": "Custom",     "use_when": "Full control, specific requirements, no overhead"},
        ],
    },
    "memory_type": {
        "question": "What memory type to use?",
        "decision_matrix": [
            {"option": "In-context (window)", "use_when": "Short sessions, simple conversations"},
            {"option": "Vector DB memory",    "use_when": "Long-term, semantic search over history"},
            {"option": "SQL/KV store",         "use_when": "Structured facts, exact lookup needed"},
            {"option": "Episodic (summary)",   "use_when": "Very long sessions, compress old context"},
            {"option": "Hybrid",               "use_when": "Production systems (combine all above)"},
        ],
    },
}


def main():
    print("=" * 65)
    print("SYSTEM DESIGN EXAMPLES FOR AI AGENT INTERVIEWS")
    print("=" * 65)

    designs = [
        ("1. Customer Support Agent", DESIGN_1),
        ("2. Enterprise RAG Knowledge Base", DESIGN_2),
        ("3. Multi-Agent Research Pipeline", DESIGN_3),
        ("4. Real-Time Code Review Agent", DESIGN_4),
        ("5. Autonomous Monitoring Agent", DESIGN_5),
    ]

    print("\nAvailable designs:")
    for name, _ in designs:
        print(f"  {name}")

    print("\n" + "=" * 65)
    print("INTERVIEW ANSWER FRAMEWORK")
    print("=" * 65)
    print(INTERVIEW_FRAMEWORK)

    print("\n" + "=" * 65)
    print("TRADE-OFF DECISION MATRIX")
    print("=" * 65)
    for category, data in TRADEOFF_MATRIX.items():
        print(f"\n{data['question']}")
        print("-" * 50)
        for opt in data["decision_matrix"]:
            print(f"  {opt['option']:<22} → {opt['use_when']}")

    # Print one full design as example
    print("\n" + "=" * 65)
    print("FULL EXAMPLE: Customer Support Agent")
    print("=" * 65)
    print(DESIGN_1)


if __name__ == "__main__":
    main()
