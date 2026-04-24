"""
Module 6.2: System Design — Runnable Code Implementations
==========================================================

Each design pattern from the interview guide implemented as
working, runnable Python code.

Run any section directly:
    python design_implementations.py

Covers:
  1.  Model Cascade         — cost-optimised model selection
  2.  Context Window Manager— conversation trimming + summarisation
  3.  Semantic Cache        — similarity-based response caching
  4.  Hybrid Retrieval      — dense + BM25 with RRF merge
  5.  Guardrail Pipeline    — input + output safety pipeline
  6.  Circuit Breaker       — LLM provider resilience
  7.  Async Tool Execution  — parallel tool calls
  8.  Agent Session Manager — stateful conversation sessions
  9.  Cost Tracker          — per-request cost accounting
  10. Evaluation Harness    — automated quality regression testing
"""

import os
import json
import time
import asyncio
import hashlib
import threading
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI()


# =============================================================================
# 1. MODEL CASCADE
# =============================================================================

@dataclass
class CascadeConfig:
    model: str
    cost_per_1k: float
    max_tokens: int
    min_confidence: float = 0.0   # escalate below this
    temperature: float = 0.3


class ModelCascade:
    """
    Routes requests to the cheapest model that can handle the task.
    Escalates to better models only when confidence is low.

    Interview pattern: cost optimisation, model selection strategy.
    """

    DEFAULT_CHAIN = [
        CascadeConfig("gpt-4o-mini", 0.00015, 4096, min_confidence=0.80),
        CascadeConfig("gpt-4o",      0.005,   4096, min_confidence=0.0),
    ]

    def __init__(self, chain: List[CascadeConfig] = None):
        self.chain = chain or self.DEFAULT_CHAIN
        self.stats: Dict[str, int] = {c.model: 0 for c in self.chain}

    def _ask_with_confidence(
        self, model: str, messages: List[Dict], max_tokens: int, temperature: float
    ) -> Tuple[str, float]:
        """Ask model to answer AND rate its confidence."""
        conf_messages = messages + [{
            "role": "user",
            "content": (
                "Before answering, rate your confidence from 0.0 to 1.0. "
                'Respond in JSON: {"confidence": 0.9, "answer": "..."}'
            ),
        }]
        resp = client.chat.completions.create(
            model=model,
            messages=conf_messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        text = resp.choices[0].message.content.strip()
        try:
            data = json.loads(text)
            return data.get("answer", text), float(data.get("confidence", 0.5))
        except Exception:
            return text, 0.5

    def run(self, messages: List[Dict]) -> Tuple[str, str, float]:
        """
        Run cascade.
        Returns (answer, model_used, confidence).
        """
        for cfg in self.chain:
            answer, confidence = self._ask_with_confidence(
                cfg.model, messages, cfg.max_tokens, cfg.temperature
            )
            self.stats[cfg.model] += 1

            if confidence >= cfg.min_confidence:
                return answer, cfg.model, confidence

            # Too uncertain — try next (better) model
            print(f"  [{cfg.model}] confidence={confidence:.2f} < {cfg.min_confidence}, escalating...")

        return answer, self.chain[-1].model, confidence

    def get_stats(self) -> Dict:
        total = sum(self.stats.values()) or 1
        return {
            model: {"calls": n, "pct": f"{100*n/total:.0f}%"}
            for model, n in self.stats.items()
        }


# =============================================================================
# 2. CONTEXT WINDOW MANAGER
# =============================================================================

class ContextWindowManager:
    """
    Prevents context overflow through intelligent trimming + summarisation.

    Interview pattern: memory management, long-running conversations.
    """

    def __init__(
        self,
        max_tokens: int = 8000,
        summary_model: str = "gpt-4o-mini",
        keep_recent_n: int = 6,
    ):
        self.max_tokens = max_tokens
        self.summary_model = summary_model
        self.keep_recent_n = keep_recent_n
        self._summary: Optional[str] = None

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """Rough token estimate (4 chars ≈ 1 token)."""
        return len(text) // 4

    def _count_message_tokens(self, messages: List[Dict]) -> int:
        return sum(self.estimate_tokens(m.get("content", "")) for m in messages)

    def _summarise_old_turns(self, messages: List[Dict]) -> str:
        """Compress older messages into a summary."""
        conversation_text = "\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in messages
        )
        resp = client.chat.completions.create(
            model=self.summary_model,
            messages=[{
                "role": "user",
                "content": (
                    "Summarise this conversation in 3-5 bullet points, "
                    "preserving all important facts and decisions:\n\n"
                    + conversation_text
                ),
            }],
            max_tokens=300,
            temperature=0,
        )
        return resp.choices[0].message.content

    def trim(self, messages: List[Dict]) -> List[Dict]:
        """
        Returns a trimmed message list that fits within max_tokens.
        Strategy:
          1. Always keep system prompt
          2. Keep last keep_recent_n messages verbatim
          3. Summarise everything else into a single context message
        """
        system_msgs = [m for m in messages if m["role"] == "system"]
        non_system  = [m for m in messages if m["role"] != "system"]

        if self._count_message_tokens(messages) <= self.max_tokens:
            return messages

        # Split: old (to summarise) + recent (to keep)
        old_msgs    = non_system[:-self.keep_recent_n]
        recent_msgs = non_system[-self.keep_recent_n:]

        if not old_msgs:
            return messages  # nothing to compress

        # Summarise old turns
        new_summary = self._summarise_old_turns(old_msgs)
        if self._summary:
            new_summary = self._summary + "\n" + new_summary
        self._summary = new_summary

        summary_msg = {
            "role": "system",
            "content": f"[Conversation summary so far]\n{self._summary}",
        }

        trimmed = system_msgs + [summary_msg] + recent_msgs
        print(f"  Trimmed context: {self._count_message_tokens(messages)} → {self._count_message_tokens(trimmed)} tokens")
        return trimmed


# =============================================================================
# 3. SEMANTIC CACHE
# =============================================================================

@dataclass
class CacheEntry:
    query_embedding: List[float]
    response: str
    created_at: datetime
    hits: int = 0


class SemanticCache:
    """
    Cache LLM responses by semantic similarity.
    Returns cached response if a similar enough query was seen before.

    Interview pattern: latency reduction, cost optimisation.
    Typical hit rate: 20-40% in production.
    """

    def __init__(
        self,
        similarity_threshold: float = 0.95,
        max_entries: int = 1000,
        ttl_minutes: int = 60,
        embedding_model: str = "text-embedding-3-small",
    ):
        self.threshold = similarity_threshold
        self.max_entries = max_entries
        self.ttl = timedelta(minutes=ttl_minutes)
        self.embedding_model = embedding_model
        self._cache: List[CacheEntry] = []
        self._hits = 0
        self._misses = 0

    def _embed(self, text: str) -> List[float]:
        resp = client.embeddings.create(model=self.embedding_model, input=text)
        return resp.data[0].embedding

    @staticmethod
    def _cosine_similarity(a: List[float], b: List[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        mag_a = sum(x * x for x in a) ** 0.5
        mag_b = sum(x * x for x in b) ** 0.5
        return dot / (mag_a * mag_b + 1e-10)

    def _evict_expired(self):
        now = datetime.now()
        self._cache = [e for e in self._cache if now - e.created_at < self.ttl]

    def get(self, query: str) -> Optional[str]:
        """Return cached response if similarity ≥ threshold, else None."""
        self._evict_expired()
        if not self._cache:
            self._misses += 1
            return None

        query_emb = self._embed(query)
        best_score, best_entry = 0.0, None

        for entry in self._cache:
            score = self._cosine_similarity(query_emb, entry.query_embedding)
            if score > best_score:
                best_score, best_entry = score, entry

        if best_score >= self.threshold and best_entry:
            best_entry.hits += 1
            self._hits += 1
            print(f"  Cache HIT (similarity={best_score:.3f})")
            return best_entry.response

        self._misses += 1
        return None

    def set(self, query: str, response: str):
        """Store a query-response pair."""
        self._evict_expired()
        if len(self._cache) >= self.max_entries:
            # Evict least-recently-used
            self._cache.sort(key=lambda e: (e.hits, e.created_at))
            self._cache = self._cache[len(self._cache) // 4:]

        embedding = self._embed(query)
        self._cache.append(CacheEntry(
            query_embedding=embedding,
            response=response,
            created_at=datetime.now(),
        ))

    @property
    def hit_rate(self) -> float:
        total = self._hits + self._misses
        return self._hits / total if total else 0.0

    def stats(self) -> Dict:
        return {
            "entries": len(self._cache),
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": f"{self.hit_rate:.0%}",
        }


# =============================================================================
# 4. CIRCUIT BREAKER
# =============================================================================

class CircuitState(Enum):
    CLOSED    = "closed"     # normal operation
    OPEN      = "open"       # blocking requests (fast fail)
    HALF_OPEN = "half_open"  # testing recovery


class CircuitBreaker:
    """
    Prevents cascading failures when an LLM provider is down.

    Interview pattern: resilience, fault tolerance.
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        success_threshold: int = 2,
        timeout_seconds: float = 60.0,
        name: str = "default",
    ):
        self.failure_threshold = failure_threshold
        self.success_threshold = success_threshold
        self.timeout = timeout_seconds
        self.name = name

        self._state = CircuitState.CLOSED
        self._failures = 0
        self._successes = 0
        self._opened_at: Optional[float] = None
        self._lock = threading.Lock()

    @property
    def state(self) -> CircuitState:
        with self._lock:
            if self._state == CircuitState.OPEN:
                if time.monotonic() - self._opened_at >= self.timeout:
                    self._state = CircuitState.HALF_OPEN
                    self._successes = 0
            return self._state

    def call(self, fn: Callable, *args, **kwargs) -> Any:
        """Execute fn through the circuit breaker."""
        current_state = self.state

        if current_state == CircuitState.OPEN:
            raise RuntimeError(
                f"Circuit '{self.name}' is OPEN. "
                f"Retry after {self.timeout - (time.monotonic() - self._opened_at):.0f}s"
            )

        try:
            result = fn(*args, **kwargs)
            self._on_success()
            return result
        except Exception as e:
            self._on_failure()
            raise

    def _on_success(self):
        with self._lock:
            self._failures = 0
            if self._state == CircuitState.HALF_OPEN:
                self._successes += 1
                if self._successes >= self.success_threshold:
                    self._state = CircuitState.CLOSED
                    print(f"  Circuit '{self.name}' → CLOSED (recovered)")

    def _on_failure(self):
        with self._lock:
            self._failures += 1
            if self._failures >= self.failure_threshold:
                self._state = CircuitState.OPEN
                self._opened_at = time.monotonic()
                print(f"  Circuit '{self.name}' → OPEN (too many failures)")

    def status(self) -> Dict:
        return {
            "name": self.name,
            "state": self.state.value,
            "failures": self._failures,
        }


# =============================================================================
# 5. PROVIDER FALLBACK CHAIN
# =============================================================================

class LLMProviderChain:
    """
    Tries LLM providers in order; falls back on failure.

    Interview pattern: reliability, multi-provider strategy.
    """

    def __init__(self, providers: List[Dict[str, Any]]):
        self.providers = providers
        self.breakers = {
            p["model"]: CircuitBreaker(name=p["model"], failure_threshold=3)
            for p in providers
        }

    def chat(self, messages: List[Dict], **kwargs) -> Tuple[str, str]:
        """
        Returns (response_text, model_used).
        Tries providers in order, skipping open circuits.
        """
        last_error = None
        for provider in self.providers:
            model = provider["model"]
            breaker = self.breakers[model]

            try:
                def _call():
                    return client.chat.completions.create(
                        model=model,
                        messages=messages,
                        max_tokens=provider.get("max_tokens", 1024),
                        temperature=provider.get("temperature", 0.3),
                    )

                response = breaker.call(_call)
                return response.choices[0].message.content, model

            except RuntimeError as e:
                print(f"  [{model}] circuit open — skipping")
                continue
            except Exception as e:
                print(f"  [{model}] failed: {type(e).__name__} — trying next")
                last_error = e
                continue

        raise RuntimeError(f"All providers failed. Last error: {last_error}")

    def status(self) -> Dict:
        return {model: b.status() for model, b in self.breakers.items()}


# =============================================================================
# 6. ASYNC PARALLEL TOOL EXECUTOR
# =============================================================================

@dataclass
class ToolCall:
    id: str
    name: str
    arguments: Dict[str, Any]


@dataclass
class ToolResult:
    tool_call_id: str
    name: str
    result: Any
    error: Optional[str] = None
    latency_ms: float = 0.0


class AsyncToolExecutor:
    """
    Execute multiple tool calls in parallel.

    Interview pattern: latency reduction through parallelism.
    3 parallel tools = same latency as 1 sequential tool.
    """

    def __init__(self, tools: Dict[str, Callable]):
        self.tools = tools

    async def _execute_one(self, tc: ToolCall) -> ToolResult:
        start = time.time()
        fn = self.tools.get(tc.name)
        if not fn:
            return ToolResult(tc.id, tc.name, None, f"Unknown tool: {tc.name}")
        try:
            if asyncio.iscoroutinefunction(fn):
                result = await fn(**tc.arguments)
            else:
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(None, lambda: fn(**tc.arguments))
            return ToolResult(tc.id, tc.name, result, latency_ms=(time.time() - start) * 1000)
        except Exception as e:
            return ToolResult(tc.id, tc.name, None, str(e), (time.time() - start) * 1000)

    async def execute_all(self, tool_calls: List[ToolCall]) -> List[ToolResult]:
        """Execute all tool calls in parallel."""
        tasks = [self._execute_one(tc) for tc in tool_calls]
        return await asyncio.gather(*tasks)

    def execute_parallel(self, tool_calls: List[ToolCall]) -> List[ToolResult]:
        """Sync wrapper around async execution."""
        return asyncio.run(self.execute_all(tool_calls))

    def to_messages(self, results: List[ToolResult]) -> List[Dict]:
        """Convert results back to OpenAI tool_result messages."""
        return [
            {
                "role": "tool",
                "tool_call_id": r.tool_call_id,
                "content": json.dumps(r.result) if r.error is None else f"Error: {r.error}",
            }
            for r in results
        ]


# =============================================================================
# 7. COST TRACKER
# =============================================================================

MODEL_PRICES = {
    "gpt-4o":             {"input": 0.005,   "output": 0.015},
    "gpt-4o-mini":        {"input": 0.00015, "output": 0.0006},
    "text-embedding-3-small": {"input": 0.00002, "output": 0.0},
}


@dataclass
class RequestCost:
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    timestamp: datetime = field(default_factory=datetime.now)
    request_id: str = ""


class CostTracker:
    """
    Track token usage and cost per request, per model, per day.

    Interview pattern: cost monitoring, budget enforcement.
    """

    def __init__(self, daily_budget_usd: float = 10.0):
        self.daily_budget = daily_budget_usd
        self._records: List[RequestCost] = []
        self._lock = threading.Lock()

    def record(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        request_id: str = "",
    ) -> RequestCost:
        prices = MODEL_PRICES.get(model, {"input": 0.001, "output": 0.002})
        cost = (input_tokens * prices["input"] + output_tokens * prices["output"]) / 1000

        record = RequestCost(model, input_tokens, output_tokens, cost, request_id=request_id)
        with self._lock:
            self._records.append(record)

        return record

    def today_spend(self) -> float:
        today = datetime.now().date()
        with self._lock:
            return sum(r.cost_usd for r in self._records if r.timestamp.date() == today)

    def is_over_budget(self) -> bool:
        return self.today_spend() >= self.daily_budget

    def summary(self) -> Dict:
        with self._lock:
            by_model: Dict[str, Dict] = {}
            for r in self._records:
                if r.model not in by_model:
                    by_model[r.model] = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
                by_model[r.model]["calls"] += 1
                by_model[r.model]["input_tokens"] += r.input_tokens
                by_model[r.model]["output_tokens"] += r.output_tokens
                by_model[r.model]["cost_usd"] += r.cost_usd

        return {
            "today_spend": f"${self.today_spend():.4f}",
            "daily_budget": f"${self.daily_budget:.2f}",
            "budget_remaining": f"${max(0, self.daily_budget - self.today_spend()):.4f}",
            "by_model": {k: {**v, "cost_usd": f"${v['cost_usd']:.4f}"} for k, v in by_model.items()},
        }


# =============================================================================
# 8. EVALUATION HARNESS
# =============================================================================

@dataclass
class EvalCase:
    id: str
    query: str
    expected_keywords: List[str]    # any of these should appear in output
    forbidden_keywords: List[str] = field(default_factory=list)
    min_length: int = 20
    category: str = "general"


@dataclass
class EvalResult:
    case_id: str
    passed: bool
    score: float        # 0-1
    issues: List[str]
    latency_ms: float
    model_used: str
    output_preview: str


class EvaluationHarness:
    """
    Automated regression testing for agent responses.

    Interview pattern: evaluation, quality monitoring, CI/CD for agents.
    """

    def __init__(self, agent_fn: Callable[[str], str], judge_model: str = "gpt-4o-mini"):
        self.agent = agent_fn
        self.judge_model = judge_model
        self.history: List[Dict] = []

    def _keyword_score(self, output: str, expected: List[str], forbidden: List[str]) -> Tuple[float, List[str]]:
        output_lower = output.lower()
        issues = []
        hits = sum(1 for kw in expected if kw.lower() in output_lower)
        score = hits / len(expected) if expected else 1.0

        for kw in forbidden:
            if kw.lower() in output_lower:
                issues.append(f"Forbidden keyword found: '{kw}'")
                score = max(0.0, score - 0.3)

        return score, issues

    def _llm_judge(self, query: str, output: str, case: EvalCase) -> Tuple[float, str]:
        """Use LLM to evaluate quality when keyword scoring isn't enough."""
        prompt = (
            f"Evaluate this AI response.\n\n"
            f"Query: {query}\n"
            f"Response: {output}\n\n"
            f"Expected to mention: {', '.join(case.expected_keywords)}\n"
            f"Must NOT mention: {', '.join(case.forbidden_keywords) or 'nothing'}\n\n"
            f"Score 0.0-1.0 and explain briefly.\n"
            f'JSON: {{"score": 0.8, "reason": "..."}}'
        )
        resp = client.chat.completions.create(
            model=self.judge_model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=150, temperature=0,
        )
        try:
            data = json.loads(resp.choices[0].message.content)
            return float(data["score"]), data.get("reason", "")
        except Exception:
            return 0.5, "parse error"

    def run(self, cases: List[EvalCase], use_llm_judge: bool = False) -> List[EvalResult]:
        results = []
        for case in cases:
            start = time.time()
            output = self.agent(case.query)
            latency = (time.time() - start) * 1000

            score, issues = self._keyword_score(output, case.expected_keywords, case.forbidden_keywords)

            if len(output) < case.min_length:
                issues.append(f"Output too short ({len(output)} < {case.min_length} chars)")
                score *= 0.5

            if use_llm_judge:
                llm_score, reason = self._llm_judge(case.query, output, case)
                score = (score + llm_score) / 2
                if reason:
                    issues.append(f"LLM judge: {reason}")

            results.append(EvalResult(
                case_id=case.id,
                passed=score >= 0.6,
                score=score,
                issues=issues,
                latency_ms=latency,
                model_used="agent",
                output_preview=output[:100],
            ))

        # Store run summary
        pass_rate = sum(1 for r in results if r.passed) / len(results) if results else 0
        self.history.append({"timestamp": datetime.now().isoformat(), "pass_rate": pass_rate})
        return results

    def report(self, results: List[EvalResult]):
        passed = sum(1 for r in results if r.passed)
        print(f"\n{'='*50}")
        print(f"Evaluation Report: {passed}/{len(results)} passed ({100*passed/len(results):.0f}%)")
        print(f"{'='*50}")
        for r in results:
            icon = "✅" if r.passed else "❌"
            print(f"  {icon} [{r.case_id}] score={r.score:.2f} latency={r.latency_ms:.0f}ms")
            for issue in r.issues:
                print(f"       ⚠ {issue}")
        if len(self.history) > 1:
            prev = self.history[-2]["pass_rate"]
            curr = self.history[-1]["pass_rate"]
            delta = curr - prev
            trend = "📈" if delta >= 0 else "📉"
            print(f"\n  {trend} Pass rate trend: {prev:.0%} → {curr:.0%} ({delta:+.0%})")


# =============================================================================
# 9. AGENT SESSION MANAGER (Stateful)
# =============================================================================

@dataclass
class Session:
    session_id: str
    user_id: str
    messages: List[Dict] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    last_active: datetime = field(default_factory=datetime.now)
    token_count: int = 0


class SessionManager:
    """
    Manages agent sessions: create, load, save, expire.

    Interview pattern: stateful agents, horizontal scaling.
    In production: back this with Redis (TTL) + PostgreSQL (history).
    """

    def __init__(self, ttl_minutes: int = 60, max_sessions: int = 1000):
        self._sessions: Dict[str, Session] = {}
        self.ttl = timedelta(minutes=ttl_minutes)
        self.max_sessions = max_sessions
        self._lock = threading.Lock()

    def create(self, user_id: str, system_prompt: str = "") -> Session:
        """Create a new session."""
        session_id = hashlib.md5(f"{user_id}{time.time()}".encode()).hexdigest()[:16]
        session = Session(session_id=session_id, user_id=user_id)
        if system_prompt:
            session.messages.append({"role": "system", "content": system_prompt})

        with self._lock:
            self._evict_expired()
            self._sessions[session_id] = session

        return session

    def get(self, session_id: str) -> Optional[Session]:
        """Load a session by ID."""
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return None
            if datetime.now() - session.last_active > self.ttl:
                del self._sessions[session_id]
                return None
            session.last_active = datetime.now()
            return session

    def add_message(self, session_id: str, role: str, content: str) -> bool:
        session = self.get(session_id)
        if not session:
            return False
        session.messages.append({"role": role, "content": content})
        session.token_count += len(content) // 4
        return True

    def _evict_expired(self):
        now = datetime.now()
        expired = [sid for sid, s in self._sessions.items()
                   if now - s.last_active > self.ttl]
        for sid in expired:
            del self._sessions[sid]

        if len(self._sessions) > self.max_sessions:
            oldest = sorted(self._sessions.items(), key=lambda x: x[1].last_active)
            for sid, _ in oldest[:len(self._sessions) - self.max_sessions]:
                del self._sessions[sid]

    def stats(self) -> Dict:
        with self._lock:
            self._evict_expired()
            return {
                "active_sessions": len(self._sessions),
                "max_sessions": self.max_sessions,
            }


# =============================================================================
# 10. DEMO — Run All Patterns
# =============================================================================

def demo_circuit_breaker():
    print("\n📌 CIRCUIT BREAKER")
    print("-" * 40)

    call_count = 0
    def flaky_api(fail_times=3):
        nonlocal call_count
        call_count += 1
        if call_count <= fail_times:
            raise ConnectionError(f"API down (call {call_count})")
        return f"Success on call {call_count}"

    cb = CircuitBreaker(failure_threshold=3, timeout_seconds=2, name="test-api")

    for i in range(7):
        try:
            result = cb.call(flaky_api, fail_times=3)
            print(f"  Call {i+1}: ✅ {result}")
        except RuntimeError as e:
            print(f"  Call {i+1}: ⚡ Fast-fail: {str(e)[:50]}")
        except Exception as e:
            print(f"  Call {i+1}: ❌ {str(e)[:50]}")
        time.sleep(0.1)

    print(f"  Status: {cb.status()}")


def demo_cost_tracker():
    print("\n📌 COST TRACKER")
    print("-" * 40)

    tracker = CostTracker(daily_budget_usd=1.0)

    calls = [
        ("gpt-4o-mini", 500, 200),
        ("gpt-4o-mini", 800, 350),
        ("gpt-4o",      1200, 600),
    ]
    for model, inp, out in calls:
        record = tracker.record(model, inp, out)
        print(f"  {model}: ${record.cost_usd:.5f} ({inp}+{out} tokens)")

    print(f"\n  Summary:")
    summary = tracker.summary()
    print(f"  Today's spend:  {summary['today_spend']}")
    print(f"  Budget:         {summary['daily_budget']}")
    print(f"  Remaining:      {summary['budget_remaining']}")


def demo_session_manager():
    print("\n📌 SESSION MANAGER")
    print("-" * 40)

    sm = SessionManager(ttl_minutes=30)
    session = sm.create("user_123", "You are a helpful assistant.")
    sid = session.session_id

    sm.add_message(sid, "user", "What is Python?")
    sm.add_message(sid, "assistant", "Python is a programming language.")
    sm.add_message(sid, "user", "What version is current?")

    loaded = sm.get(sid)
    print(f"  Session: {sid}")
    print(f"  Messages: {len(loaded.messages)}")
    print(f"  Token count: {loaded.token_count}")
    print(f"  Stats: {sm.stats()}")


def demo_parallel_tools():
    print("\n📌 PARALLEL TOOL EXECUTION")
    print("-" * 40)

    def search(query: str) -> str:
        time.sleep(0.3)   # simulate I/O
        return f"Results for: {query}"

    def get_weather(city: str) -> str:
        time.sleep(0.2)
        return f"Weather in {city}: 22°C sunny"

    def calculator(expression: str) -> str:
        return str(eval(expression.replace("^", "**")))

    executor = AsyncToolExecutor({
        "search": search,
        "get_weather": get_weather,
        "calculator": calculator,
    })

    tool_calls = [
        ToolCall("1", "search",      {"query": "AI agents 2024"}),
        ToolCall("2", "get_weather", {"city": "London"}),
        ToolCall("3", "calculator",  {"expression": "2^10"}),
    ]

    start = time.time()
    results = executor.execute_parallel(tool_calls)
    elapsed = (time.time() - start) * 1000

    for r in results:
        print(f"  {r.name}: {r.result} ({r.latency_ms:.0f}ms)")

    print(f"\n  Total (parallel): {elapsed:.0f}ms")
    print(f"  Sequential would be: {sum(r.latency_ms for r in results):.0f}ms")
    print(f"  Speedup: {sum(r.latency_ms for r in results) / elapsed:.1f}x")


def demo_evaluation_harness():
    print("\n📌 EVALUATION HARNESS (mock agent)")
    print("-" * 40)

    def mock_agent(query: str) -> str:
        responses = {
            "capital of france": "The capital of France is Paris, a major European city.",
            "python release":    "Python was first released in 1991 by Guido van Rossum.",
            "what is rag":       "RAG (Retrieval-Augmented Generation) combines retrieval with generation.",
        }
        for k, v in responses.items():
            if k in query.lower():
                return v
        return "I don't know the answer to that."

    harness = EvaluationHarness(mock_agent)

    cases = [
        EvalCase("capital",  "What is the capital of France?",       ["Paris"], []),
        EvalCase("python",   "When was Python first released?",       ["1991"],  []),
        EvalCase("rag",      "What is RAG in AI?",                   ["retrieval", "generation"], []),
        EvalCase("unknown",  "What is the population of Mars?",       ["don't know", "uncertain"], ["1 million"]),
    ]

    results = harness.run(cases)
    harness.report(results)


def main():
    print("=" * 55)
    print("SYSTEM DESIGN PATTERN IMPLEMENTATIONS")
    print("=" * 55)
    print("(No LLM calls in this demo — all patterns shown with mocks)\n")

    demo_circuit_breaker()
    demo_cost_tracker()
    demo_session_manager()
    demo_parallel_tools()
    demo_evaluation_harness()

    print("\n\n📌 PATTERNS AVAILABLE (require OpenAI key for LLM calls):")
    print("-" * 55)
    patterns = [
        ("ModelCascade",        "Cost-optimised model routing"),
        ("ContextWindowManager","Conversation trimming + summarisation"),
        ("SemanticCache",       "Similarity-based response caching"),
        ("LLMProviderChain",    "Multi-provider fallback"),
        ("AsyncToolExecutor",   "Parallel tool execution"),
        ("CostTracker",         "Per-request cost accounting"),
        ("EvaluationHarness",   "Automated quality regression tests"),
        ("SessionManager",      "Stateful conversation sessions"),
    ]
    for name, desc in patterns:
        print(f"  {name:<25} → {desc}")


if __name__ == "__main__":
    main()
