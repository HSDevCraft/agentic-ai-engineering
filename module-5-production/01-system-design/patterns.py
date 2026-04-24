"""
Module 5.1: Production Agent System Design Patterns
====================================================

Key architectural patterns for production AI agents:
1. Single Agent with Tools
2. Supervisor-Worker (Hierarchical)
3. Pipeline / Chain
4. Parallel Fan-out / Fan-in
5. Router / Dispatcher
6. Event-Driven (async)
7. Human-in-the-Loop
"""

import asyncio
import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed


# =============================================================================
# 1. Shared Data Structures
# =============================================================================

class TaskStatus(Enum):
    PENDING   = "pending"
    RUNNING   = "running"
    SUCCESS   = "success"
    FAILED    = "failed"
    SKIPPED   = "skipped"
    WAITING   = "waiting_human"


@dataclass
class AgentInput:
    query: str
    context: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    request_id: str = field(default_factory=lambda: f"req_{int(time.time()*1000)}")


@dataclass
class AgentOutput:
    result: Any
    status: TaskStatus = TaskStatus.SUCCESS
    error: Optional[str] = None
    steps: List[Dict] = field(default_factory=list)
    latency_ms: float = 0.0
    tokens_used: int = 0
    cost: float = 0.0

    def add_step(self, name: str, output: Any, latency_ms: float = 0):
        self.steps.append({"name": name, "output": str(output)[:200], "latency_ms": latency_ms})


# =============================================================================
# 2. Pattern 1 — Single Agent with Tools  (baseline)
# =============================================================================

class Tool:
    def __init__(self, name: str, func: Callable, description: str):
        self.name = name
        self.func = func
        self.description = description

    def run(self, **kwargs) -> Any:
        return self.func(**kwargs)


class SingleAgentPattern:
    """
    Pattern 1: One agent, many tools.

    Use when:
    - Tasks fit in a single LLM context window
    - Sequential tool use is sufficient
    - Simplicity is preferred over specialisation

    Pros:  simple, easy to debug
    Cons:  bottleneck, context-window limited
    """

    def __init__(self, tools: List[Tool]):
        self.tools: Dict[str, Tool] = {t.name: t for t in tools}

    def run(self, inp: AgentInput) -> AgentOutput:
        start = time.time()
        out = AgentOutput(result=None)

        # Simulate ReAct loop
        for i in range(5):
            # (In real code, call LLM here)
            tool_name = list(self.tools.keys())[i % len(self.tools)]
            tool = self.tools[tool_name]
            result = tool.run(query=inp.query)
            out.add_step(tool_name, result)
            out.result = result
            break  # one step demo

        out.latency_ms = (time.time() - start) * 1000
        return out


# =============================================================================
# 3. Pattern 2 — Supervisor / Worker (Hierarchical)
# =============================================================================

class WorkerAgent:
    """Specialist agent focused on one domain."""

    def __init__(self, name: str, domain: str):
        self.name = name
        self.domain = domain

    def run(self, task: str) -> str:
        # Simulate domain-specific work
        time.sleep(0.01)
        return f"[{self.name}] handled '{task[:40]}' in domain={self.domain}"


class SupervisorPattern:
    """
    Pattern 2: Supervisor decomposes task → delegates to workers → aggregates.

    Use when:
    - Tasks span multiple specialised domains
    - Parallel execution is beneficial
    - You need a coordinator for quality control

    Pros:  parallelism, specialisation, quality control
    Cons:  more complex, supervisor is a bottleneck
    """

    def __init__(self, workers: List[WorkerAgent]):
        self.workers: Dict[str, WorkerAgent] = {w.name: w for w in workers}

    def _decompose(self, query: str) -> List[Tuple[str, str]]:
        """Return list of (worker_name, subtask). In prod, use LLM."""
        workers = list(self.workers.keys())
        return [(w, f"{query} [{i+1}/{len(workers)}]") for i, w in enumerate(workers)]

    def _aggregate(self, results: Dict[str, str]) -> str:
        """Combine worker outputs. In prod, use LLM."""
        return "\n".join(f"• {k}: {v}" for k, v in results.items())

    def run(self, inp: AgentInput, parallel: bool = True) -> AgentOutput:
        start = time.time()
        out = AgentOutput(result=None)

        subtasks = self._decompose(inp.query)
        results: Dict[str, str] = {}

        if parallel:
            with ThreadPoolExecutor(max_workers=len(self.workers)) as executor:
                futures = {
                    executor.submit(self.workers[w].run, task): w
                    for w, task in subtasks if w in self.workers
                }
                for future in as_completed(futures):
                    worker_name = futures[future]
                    results[worker_name] = future.result()
                    out.add_step(worker_name, results[worker_name])
        else:
            for worker_name, task in subtasks:
                if worker_name in self.workers:
                    results[worker_name] = self.workers[worker_name].run(task)
                    out.add_step(worker_name, results[worker_name])

        out.result = self._aggregate(results)
        out.latency_ms = (time.time() - start) * 1000
        return out


# =============================================================================
# 4. Pattern 3 — Pipeline / Chain
# =============================================================================

@dataclass
class PipelineStage:
    name: str
    processor: Callable[[Any], Any]
    condition: Optional[Callable[[Any], bool]] = None  # skip if False
    fallback: Optional[Callable[[Any, Exception], Any]] = None


class PipelinePattern:
    """
    Pattern 3: Data flows through ordered stages.

    Use when:
    - Processing has clear sequential phases (fetch → parse → enrich → respond)
    - Each stage transforms/enriches the data
    - You want per-stage error handling

    Pros:  clear data lineage, easy to add/remove stages
    Cons:  sequential (no parallelism), stage failures stop pipeline
    """

    def __init__(self, stages: List[PipelineStage]):
        self.stages = stages

    def run(self, inp: AgentInput) -> AgentOutput:
        start = time.time()
        out = AgentOutput(result=None)
        data: Any = inp.query

        for stage in self.stages:
            # Check condition (optional skip)
            if stage.condition and not stage.condition(data):
                out.add_step(stage.name, "SKIPPED")
                continue

            stage_start = time.time()
            try:
                data = stage.processor(data)
                out.add_step(stage.name, data, (time.time() - stage_start) * 1000)
            except Exception as e:
                if stage.fallback:
                    data = stage.fallback(data, e)
                    out.add_step(stage.name, f"FALLBACK: {data}")
                else:
                    out.status = TaskStatus.FAILED
                    out.error = f"Stage '{stage.name}' failed: {e}"
                    return out

        out.result = data
        out.latency_ms = (time.time() - start) * 1000
        return out


# =============================================================================
# 5. Pattern 4 — Fan-out / Fan-in (Parallel Specialisation)
# =============================================================================

class FanOutFanInPattern:
    """
    Pattern 4: One input → many parallel agents → combined output.

    Use when:
    - You need multiple independent analyses of the same input
    - Speed matters (parallel > sequential)
    - Results need to be merged/voted on

    Pros:  fastest for parallel work, redundancy possible
    Cons:  all workers see same input, aggregation can be complex
    """

    def __init__(self, agents: Dict[str, Callable[[str], Any]]):
        self.agents = agents

    def _merge(self, results: Dict[str, Any]) -> Any:
        """Merge parallel results. Override for custom logic."""
        return results

    def run(self, inp: AgentInput, timeout: float = 30.0) -> AgentOutput:
        start = time.time()
        out = AgentOutput(result=None)
        results: Dict[str, Any] = {}

        with ThreadPoolExecutor(max_workers=len(self.agents)) as executor:
            futures = {
                executor.submit(fn, inp.query): name
                for name, fn in self.agents.items()
            }
            for future in as_completed(futures, timeout=timeout):
                name = futures[future]
                try:
                    results[name] = future.result()
                    out.add_step(name, results[name])
                except Exception as e:
                    results[name] = f"ERROR: {e}"
                    out.add_step(name, results[name])

        out.result = self._merge(results)
        out.latency_ms = (time.time() - start) * 1000
        return out


# =============================================================================
# 6. Pattern 5 — Router / Dispatcher
# =============================================================================

@dataclass
class Route:
    name: str
    condition: Callable[[str], bool]
    handler: Callable[[AgentInput], AgentOutput]
    priority: int = 0


class RouterPattern:
    """
    Pattern 5: Route incoming requests to the right agent.

    Use when:
    - Different query types need different handling
    - Cost optimisation (cheap model for simple queries)
    - A/B testing different agent implementations

    Pros:  cost-efficient, flexible, easy to add new routes
    Cons:  routing logic can become complex, mis-routing harms quality
    """

    def __init__(self, routes: List[Route], default_handler: Callable[[AgentInput], AgentOutput] = None):
        self.routes = sorted(routes, key=lambda r: r.priority, reverse=True)
        self.default_handler = default_handler
        self._route_stats: Dict[str, int] = {}

    def run(self, inp: AgentInput) -> AgentOutput:
        for route in self.routes:
            if route.condition(inp.query):
                self._route_stats[route.name] = self._route_stats.get(route.name, 0) + 1
                out = route.handler(inp)
                out.add_step("router", f"routed_to={route.name}")
                return out

        if self.default_handler:
            return self.default_handler(inp)

        return AgentOutput(result=None, status=TaskStatus.FAILED, error="No route matched")

    def get_stats(self) -> Dict[str, int]:
        return dict(self._route_stats)


# =============================================================================
# 7. Pattern 6 — Async Event-Driven
# =============================================================================

class AsyncPipelinePattern:
    """
    Pattern 6: Async pipeline for high-throughput, non-blocking agents.

    Use when:
    - High concurrency (100s of simultaneous requests)
    - I/O-bound tasks (API calls, DB lookups)
    - Streaming responses required

    Pros:  handles concurrency efficiently, non-blocking
    Cons:  complex error handling, harder to debug
    """

    def __init__(self, stages: List[Callable]):
        self.stages = stages

    async def run_async(self, inp: AgentInput) -> AgentOutput:
        start = time.time()
        out = AgentOutput(result=None)
        data: Any = inp.query

        for stage in self.stages:
            try:
                if asyncio.iscoroutinefunction(stage):
                    data = await stage(data)
                else:
                    loop = asyncio.get_event_loop()
                    data = await loop.run_in_executor(None, stage, data)
                out.add_step(stage.__name__, data)
            except Exception as e:
                out.status = TaskStatus.FAILED
                out.error = str(e)
                return out

        out.result = data
        out.latency_ms = (time.time() - start) * 1000
        return out

    def run(self, inp: AgentInput) -> AgentOutput:
        return asyncio.run(self.run_async(inp))


# =============================================================================
# 8. Pattern 7 — Human-in-the-Loop
# =============================================================================

class ApprovalStatus(Enum):
    APPROVED  = "approved"
    REJECTED  = "rejected"
    MODIFIED  = "modified"
    ESCALATED = "escalated"


@dataclass
class HumanReviewRequest:
    request_id: str
    action: str
    reason: str
    risk_level: str          # low / medium / high / critical
    proposed_output: Any
    deadline_seconds: float = 300.0
    created_at: datetime = field(default_factory=datetime.now)


@dataclass
class HumanReviewResponse:
    request_id: str
    status: ApprovalStatus
    reviewer_id: str
    comment: Optional[str] = None
    modified_output: Optional[Any] = None


class HumanInTheLoopPattern:
    """
    Pattern 7: Pause agent execution and wait for human approval.

    Use when:
    - Actions have irreversible side effects (send email, delete data)
    - Regulatory compliance requires human oversight
    - Confidence is below threshold

    Pros:  safety, compliance, trust
    Cons:  adds latency, requires review infrastructure
    """

    RISK_THRESHOLDS = {
        "low":      0.0,
        "medium":   0.5,
        "high":     0.8,
        "critical": 0.95,
    }

    def __init__(
        self,
        risk_assessor: Callable[[str, Any], Tuple[str, float]],
        review_handler: Callable[[HumanReviewRequest], HumanReviewResponse],
        auto_approve_below: str = "low",
    ):
        self.risk_assessor = risk_assessor
        self.review_handler = review_handler
        self.auto_approve_below = auto_approve_below

    def run(self, inp: AgentInput, proposed_output: Any) -> AgentOutput:
        start = time.time()
        out = AgentOutput(result=proposed_output)

        risk_level, confidence = self.risk_assessor(inp.query, proposed_output)
        out.add_step("risk_assessment", f"risk={risk_level}, confidence={confidence:.2f}")

        threshold = self.RISK_THRESHOLDS.get(self.auto_approve_below, 0.0)
        risk_score = self.RISK_THRESHOLDS.get(risk_level, 0.5)

        if risk_score <= threshold:
            out.add_step("approval", "auto_approved (below threshold)")
        else:
            review_req = HumanReviewRequest(
                request_id=inp.request_id,
                action="agent_response",
                reason=f"Risk level '{risk_level}' requires human review",
                risk_level=risk_level,
                proposed_output=proposed_output,
            )

            out.status = TaskStatus.WAITING
            out.add_step("human_review", "sent_for_review")

            response = self.review_handler(review_req)

            if response.status == ApprovalStatus.APPROVED:
                out.status = TaskStatus.SUCCESS
                out.add_step("approval", f"approved by {response.reviewer_id}")
            elif response.status == ApprovalStatus.MODIFIED:
                out.result = response.modified_output
                out.status = TaskStatus.SUCCESS
                out.add_step("approval", f"modified by {response.reviewer_id}")
            else:
                out.status = TaskStatus.FAILED
                out.error = f"Rejected by {response.reviewer_id}: {response.comment}"

        out.latency_ms = (time.time() - start) * 1000
        return out


# =============================================================================
# 9. Pattern Comparison Summary
# =============================================================================

PATTERN_GUIDE = {
    "single_agent":     {"complexity": 1, "parallelism": False, "use_case": "Simple Q&A, CRUD agents"},
    "supervisor_worker":{"complexity": 3, "parallelism": True,  "use_case": "Research, complex multi-domain"},
    "pipeline":         {"complexity": 2, "parallelism": False, "use_case": "ETL, document processing"},
    "fan_out_fan_in":   {"complexity": 3, "parallelism": True,  "use_case": "Multi-perspective analysis"},
    "router":           {"complexity": 2, "parallelism": False, "use_case": "Cost optimisation, A/B testing"},
    "async_event":      {"complexity": 4, "parallelism": True,  "use_case": "High-throughput services"},
    "human_in_loop":    {"complexity": 3, "parallelism": False, "use_case": "Compliance, high-risk actions"},
}


# =============================================================================
# 10. Demo
# =============================================================================

def main():
    print("=" * 60)
    print("PRODUCTION AGENT DESIGN PATTERNS")
    print("=" * 60)

    # --- Pattern 1: Single Agent ---
    print("\n📌 PATTERN 1: Single Agent")
    tools = [
        Tool("search", lambda query: f"Results for: {query}", "web search"),
        Tool("calc",   lambda query: "42",                    "calculator"),
    ]
    single = SingleAgentPattern(tools)
    r = single.run(AgentInput("What is the capital of France?"))
    print(f"  Result: {r.result} | {r.latency_ms:.1f}ms")

    # --- Pattern 2: Supervisor ---
    print("\n📌 PATTERN 2: Supervisor / Worker (parallel)")
    workers = [
        WorkerAgent("researcher", "research"),
        WorkerAgent("writer",     "writing"),
        WorkerAgent("reviewer",   "quality"),
    ]
    supervisor = SupervisorPattern(workers)
    r = supervisor.run(AgentInput("Write a blog post about AI agents"), parallel=True)
    print(f"  Steps: {len(r.steps)} | {r.latency_ms:.1f}ms")
    print(f"  Result:\n{r.result}")

    # --- Pattern 3: Pipeline ---
    print("\n📌 PATTERN 3: Pipeline")
    stages = [
        PipelineStage("fetch",   lambda q: f"[fetched] {q}"),
        PipelineStage("parse",   lambda t: t.upper()),
        PipelineStage("enrich",  lambda t: f"{t} [enriched]"),
        PipelineStage("respond", lambda t: f"Final: {t[:50]}"),
    ]
    pipeline = PipelinePattern(stages)
    r = pipeline.run(AgentInput("Tell me about LangGraph"))
    print(f"  Stages: {[s['name'] for s in r.steps]} | {r.latency_ms:.1f}ms")
    print(f"  Result: {r.result}")

    # --- Pattern 4: Fan-out / Fan-in ---
    print("\n📌 PATTERN 4: Fan-Out / Fan-In (parallel)")
    agents = {
        "sentiment": lambda q: {"sentiment": "positive", "score": 0.9},
        "entities":  lambda q: {"entities": ["AI", "agent", "LangGraph"]},
        "summary":   lambda q: {"summary": f"Summary of: {q[:30]}"},
    }
    fanout = FanOutFanInPattern(agents)
    r = fanout.run(AgentInput("Analyse this AI agent article"))
    print(f"  Parallel workers: {len(r.steps)} | {r.latency_ms:.1f}ms")
    print(f"  Result: {json.dumps(r.result, indent=2)[:200]}")

    # --- Pattern 5: Router ---
    print("\n📌 PATTERN 5: Router / Dispatcher")

    def _simple_handler(inp: AgentInput) -> AgentOutput:
        return AgentOutput(result=f"[simple] {inp.query}")

    def _complex_handler(inp: AgentInput) -> AgentOutput:
        return AgentOutput(result=f"[complex] {inp.query}")

    routes = [
        Route("simple",  lambda q: len(q) < 50,      _simple_handler,  priority=1),
        Route("complex", lambda q: len(q) >= 50,      _complex_handler, priority=0),
    ]
    router = RouterPattern(routes, default_handler=_simple_handler)
    r1 = router.run(AgentInput("Hi"))
    r2 = router.run(AgentInput("Explain the entire architecture of multi-agent systems in depth"))
    print(f"  Short query → {r1.result}")
    print(f"  Long query  → {r2.result[:50]}")
    print(f"  Route stats: {router.get_stats()}")

    # --- Pattern 7: Human-in-the-Loop ---
    print("\n📌 PATTERN 7: Human-in-the-Loop")

    def assess_risk(query: str, output: Any) -> Tuple[str, float]:
        if "delete" in query.lower() or "send" in query.lower():
            return "high", 0.85
        return "low", 0.3

    def mock_reviewer(req: HumanReviewRequest) -> HumanReviewResponse:
        print(f"  🧑 Human reviewing: risk={req.risk_level}, action={req.action}")
        return HumanReviewResponse(
            request_id=req.request_id,
            status=ApprovalStatus.APPROVED,
            reviewer_id="human_reviewer_1",
            comment="Looks good"
        )

    hitl = HumanInTheLoopPattern(
        risk_assessor=assess_risk,
        review_handler=mock_reviewer,
        auto_approve_below="low"
    )
    r = hitl.run(AgentInput("Delete all old records"), "Deleting 1,204 records...")
    print(f"  Status: {r.status.value} | Steps: {[s['name'] for s in r.steps]}")

    # --- Summary ---
    print("\n📌 PATTERN SELECTION GUIDE:")
    print("-" * 60)
    print(f"{'Pattern':<22} {'Complexity':<12} {'Parallel':<10} {'Best For'}")
    print("-" * 60)
    for name, info in PATTERN_GUIDE.items():
        print(f"  {name:<20} {'★' * info['complexity']:<12} {'✓' if info['parallelism'] else '✗':<10} {info['use_case']}")


if __name__ == "__main__":
    main()
