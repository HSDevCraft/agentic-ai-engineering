"""
Module: Open Source LLMs - Model Router & Benchmark
=====================================================

Intelligently route tasks to the right model:
- Simple tasks → small fast model (saves time + cost)
- Complex tasks → large capable model
- Code tasks    → code-specialised model
- Local private → Ollama
- High-throughput → vLLM

Also includes a benchmarking harness to compare models.
"""

import time
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple
from enum import Enum


# =============================================================================
# 1. Task Complexity Classifier
# =============================================================================

class TaskComplexity(Enum):
    SIMPLE   = "simple"    # factual Q&A, short generation
    MEDIUM   = "medium"    # reasoning, summarisation, translation
    COMPLEX  = "complex"   # multi-step reasoning, research, planning
    CODE     = "code"      # programming, debugging, code review
    CREATIVE = "creative"  # creative writing, brainstorming


class TaskClassifier:
    """
    Classify task complexity using heuristics.
    In production, use a small fast model for this.
    """

    CODE_KEYWORDS = {
        "code", "function", "class", "debug", "error", "python", "javascript",
        "implement", "algorithm", "bug", "syntax", "compile", "script", "program",
        "sql", "api", "json", "yaml", "git", "docker",
    }
    COMPLEX_KEYWORDS = {
        "analyse", "analyze", "compare", "evaluate", "design", "architecture",
        "strategy", "plan", "research", "explain why", "step by step",
        "pros and cons", "trade-off", "comprehensive", "detailed",
    }
    CREATIVE_KEYWORDS = {
        "write a story", "poem", "creative", "imagine", "fictional",
        "brainstorm", "ideas for", "generate", "invent",
    }

    def classify(self, query: str) -> Tuple[TaskComplexity, float]:
        """
        Returns (complexity, confidence).
        """
        q_lower = query.lower()
        words = set(q_lower.split())

        # Code detection
        code_hits = words & self.CODE_KEYWORDS
        if code_hits or any(kw in q_lower for kw in ("def ", "class ", "import ", "```")):
            return TaskComplexity.CODE, min(1.0, len(code_hits) * 0.3 + 0.5)

        # Creative detection
        creative_hits = sum(1 for kw in self.CREATIVE_KEYWORDS if kw in q_lower)
        if creative_hits:
            return TaskComplexity.CREATIVE, 0.7

        # Complex detection
        complex_hits = words & self.COMPLEX_KEYWORDS
        if complex_hits or len(query) > 300:
            return TaskComplexity.COMPLEX, min(1.0, len(complex_hits) * 0.2 + 0.4)

        # Length-based heuristic
        if len(query) < 50:
            return TaskComplexity.SIMPLE, 0.8

        return TaskComplexity.MEDIUM, 0.6


# =============================================================================
# 2. Model Registry
# =============================================================================

@dataclass
class ModelConfig:
    """Configuration for a single LLM."""
    name: str
    provider: str                          # "ollama", "openai", "anthropic", "hf", "vllm"
    model_id: str
    context_window: int = 8192
    cost_per_1k_tokens: float = 0.0        # 0.0 for local models
    avg_latency_ms: float = 1000.0
    strengths: List[str] = field(default_factory=list)
    weaknesses: List[str] = field(default_factory=list)
    max_output_tokens: int = 2048
    supports_tools: bool = True
    is_local: bool = False


MODEL_REGISTRY: Dict[str, ModelConfig] = {
    # --- Local (Ollama) ---
    "llama3.2": ModelConfig(
        name="Llama 3.2 3B", provider="ollama", model_id="llama3.2",
        context_window=128_000, cost_per_1k_tokens=0.0, avg_latency_ms=200,
        strengths=["fast", "low RAM", "general Q&A"],
        weaknesses=["complex reasoning", "long context"],
        is_local=True,
    ),
    "llama3.1:8b": ModelConfig(
        name="Llama 3.1 8B", provider="ollama", model_id="llama3.1:8b",
        context_window=128_000, cost_per_1k_tokens=0.0, avg_latency_ms=600,
        strengths=["tool calling", "instruction following", "general agent"],
        weaknesses=["slower than 3B"],
        is_local=True, supports_tools=True,
    ),
    "qwen2.5:14b": ModelConfig(
        name="Qwen 2.5 14B", provider="ollama", model_id="qwen2.5:14b",
        context_window=128_000, cost_per_1k_tokens=0.0, avg_latency_ms=1500,
        strengths=["reasoning", "math", "coding", "multilingual"],
        weaknesses=["requires 16GB+ RAM"],
        is_local=True, supports_tools=True,
    ),
    "codellama:7b": ModelConfig(
        name="CodeLlama 7B", provider="ollama", model_id="codellama:7b",
        context_window=16_384, cost_per_1k_tokens=0.0, avg_latency_ms=500,
        strengths=["code generation", "debugging", "code explanation"],
        weaknesses=["general reasoning", "long context"],
        is_local=True, supports_tools=False,
    ),
    # --- OpenAI ---
    "gpt-4o-mini": ModelConfig(
        name="GPT-4o Mini", provider="openai", model_id="gpt-4o-mini",
        context_window=128_000, cost_per_1k_tokens=0.00015, avg_latency_ms=800,
        strengths=["fast", "cheap", "good quality", "tool use"],
        weaknesses=["not as capable as GPT-4o"],
        is_local=False, supports_tools=True,
    ),
    "gpt-4o": ModelConfig(
        name="GPT-4o", provider="openai", model_id="gpt-4o",
        context_window=128_000, cost_per_1k_tokens=0.005, avg_latency_ms=1200,
        strengths=["best quality", "multimodal", "tool use", "reasoning"],
        weaknesses=["expensive"],
        is_local=False, supports_tools=True,
    ),
    # --- Anthropic ---
    "claude-3-haiku": ModelConfig(
        name="Claude 3 Haiku", provider="anthropic", model_id="claude-3-haiku-20240307",
        context_window=200_000, cost_per_1k_tokens=0.00025, avg_latency_ms=600,
        strengths=["fast", "cheap", "long context"],
        weaknesses=["less capable than Sonnet"],
        is_local=False,
    ),
}


# =============================================================================
# 3. Routing Rules
# =============================================================================

@dataclass
class RoutingRule:
    """A rule that maps task properties to a model."""
    name: str
    condition: Callable[[str, TaskComplexity, Dict], bool]
    preferred_models: List[str]   # ordered by preference
    reason: str


DEFAULT_ROUTING_RULES: List[RoutingRule] = [
    RoutingRule(
        name="local_only",
        condition=lambda q, c, ctx: ctx.get("privacy") == "strict",
        preferred_models=["llama3.1:8b", "qwen2.5:14b", "llama3.2"],
        reason="Privacy-sensitive data must stay local",
    ),
    RoutingRule(
        name="code_tasks",
        condition=lambda q, c, ctx: c == TaskComplexity.CODE,
        preferred_models=["codellama:7b", "qwen2.5:14b", "gpt-4o-mini"],
        reason="Code-specialised model for programming tasks",
    ),
    RoutingRule(
        name="simple_fast",
        condition=lambda q, c, ctx: c == TaskComplexity.SIMPLE and not ctx.get("high_quality"),
        preferred_models=["llama3.2", "gpt-4o-mini"],
        reason="Fast cheap model for simple queries",
    ),
    RoutingRule(
        name="complex_tasks",
        condition=lambda q, c, ctx: c == TaskComplexity.COMPLEX,
        preferred_models=["gpt-4o", "qwen2.5:14b", "llama3.1:8b"],
        reason="Best model for complex multi-step tasks",
    ),
    RoutingRule(
        name="budget_conscious",
        condition=lambda q, c, ctx: ctx.get("budget") == "low",
        preferred_models=["llama3.2", "llama3.1:8b", "gpt-4o-mini"],
        reason="Cost-optimised routing",
    ),
]


# =============================================================================
# 4. Model Router
# =============================================================================

@dataclass
class RouteDecision:
    model_key: str
    model_config: ModelConfig
    rule_triggered: str
    complexity: TaskComplexity
    confidence: float
    reason: str
    estimated_cost: float
    alternatives: List[str] = field(default_factory=list)


class ModelRouter:
    """
    Routes queries to the most appropriate model.

    Considers:
    - Task complexity
    - Available models (checks Ollama)
    - Context flags (privacy, budget, quality)
    - Cost vs quality tradeoff
    """

    def __init__(
        self,
        rules: List[RoutingRule] = None,
        registry: Dict[str, ModelConfig] = None,
        default_model: str = "llama3.1:8b",
    ):
        self.rules = rules or DEFAULT_ROUTING_RULES
        self.registry = registry or MODEL_REGISTRY
        self.classifier = TaskClassifier()
        self.default_model = default_model
        self._available_local: Optional[List[str]] = None

    def _get_available_local(self) -> List[str]:
        """Cache list of locally available Ollama models."""
        if self._available_local is None:
            try:
                import ollama
                models = [m["name"].split(":")[0] for m in ollama.Client().list().get("models", [])]
                self._available_local = models
            except Exception:
                self._available_local = []
        return self._available_local

    def _is_available(self, model_key: str) -> bool:
        cfg = self.registry.get(model_key)
        if not cfg:
            return False
        if cfg.provider == "ollama":
            available = self._get_available_local()
            return any(cfg.model_id.split(":")[0] in m for m in available)
        # Assume cloud models available if API keys set
        if cfg.provider == "openai":
            return bool(os.environ.get("OPENAI_API_KEY"))
        if cfg.provider == "anthropic":
            return bool(os.environ.get("ANTHROPIC_API_KEY"))
        return True

    def route(self, query: str, context: Dict[str, Any] = None) -> RouteDecision:
        """
        Decide which model to use for a query.

        Args:
            query:   The user query
            context: Optional flags: privacy, budget, high_quality, prefer_local

        Returns:
            RouteDecision with model and reasoning
        """
        import os
        ctx = context or {}
        complexity, confidence = self.classifier.classify(query)

        # Try rules in order
        for rule in self.rules:
            if rule.condition(query, complexity, ctx):
                for model_key in rule.preferred_models:
                    if self._is_available(model_key) and model_key in self.registry:
                        cfg = self.registry[model_key]
                        est_tokens = len(query.split()) * 3
                        est_cost = (est_tokens / 1000) * cfg.cost_per_1k_tokens

                        alts = [m for m in rule.preferred_models if m != model_key and m in self.registry]

                        return RouteDecision(
                            model_key=model_key,
                            model_config=cfg,
                            rule_triggered=rule.name,
                            complexity=complexity,
                            confidence=confidence,
                            reason=rule.reason,
                            estimated_cost=est_cost,
                            alternatives=alts[:2],
                        )

        # Fallback to default
        cfg = self.registry.get(self.default_model, list(self.registry.values())[0])
        return RouteDecision(
            model_key=self.default_model,
            model_config=cfg,
            rule_triggered="default",
            complexity=complexity,
            confidence=confidence,
            reason="No specific rule matched — using default model",
            estimated_cost=0.0,
        )

    def explain(self, query: str, context: Dict = None) -> str:
        """Explain routing decision in plain language."""
        decision = self.route(query, context)
        return (
            f"Query: '{query[:60]}'\n"
            f"Complexity: {decision.complexity.value} (confidence={decision.confidence:.0%})\n"
            f"→ Routed to: {decision.model_config.name} ({decision.model_key})\n"
            f"→ Reason: {decision.reason}\n"
            f"→ Estimated cost: ${decision.estimated_cost:.6f}\n"
            f"→ Alternatives: {decision.alternatives}"
        )


# =============================================================================
# 5. Benchmark Harness
# =============================================================================

@dataclass
class BenchmarkTask:
    id: str
    query: str
    expected_keywords: List[str] = field(default_factory=list)
    category: str = "general"
    max_tokens: int = 200


@dataclass
class ModelBenchmarkResult:
    model_key: str
    task_id: str
    output: str
    latency_ms: float
    tokens_used: int = 0
    keyword_hits: int = 0
    keyword_total: int = 0
    error: Optional[str] = None

    @property
    def keyword_score(self) -> float:
        return self.keyword_hits / self.keyword_total if self.keyword_total else 0.0


class ModelBenchmark:
    """
    Benchmark multiple models on the same tasks.
    Records latency, output quality, and cost.
    """

    STANDARD_TASKS = [
        BenchmarkTask("math",     "What is 15% of 240?",                     ["36"],       "math"),
        BenchmarkTask("factual",  "What year was Python first released?",     ["1991"],     "factual"),
        BenchmarkTask("reason",   "If all A are B and all B are C, are all A also C? Explain.", ["yes", "transitive"], "reasoning"),
        BenchmarkTask("code",     "Write a Python function to reverse a string.", ["def", "return", "[::-1]"], "code"),
        BenchmarkTask("summarise","Summarise in one sentence: RAG combines retrieval with generation for accurate answers.", ["retrieval", "generation"], "summarisation"),
    ]

    def __init__(self, llm_caller: Callable[[str, str], str]):
        """
        llm_caller(model_key, query) -> output_text
        """
        self.llm_caller = llm_caller
        self.results: List[ModelBenchmarkResult] = []

    def run(
        self,
        model_keys: List[str],
        tasks: List[BenchmarkTask] = None,
    ) -> Dict[str, Any]:
        """Run all tasks on all models."""
        tasks = tasks or self.STANDARD_TASKS
        self.results = []

        for model_key in model_keys:
            print(f"\n  Testing {model_key}...")
            for task in tasks:
                start = time.time()
                try:
                    output = self.llm_caller(model_key, task.query)
                    latency = (time.time() - start) * 1000

                    hits = sum(1 for kw in task.expected_keywords if kw.lower() in output.lower())
                    self.results.append(ModelBenchmarkResult(
                        model_key=model_key,
                        task_id=task.id,
                        output=output[:200],
                        latency_ms=latency,
                        keyword_hits=hits,
                        keyword_total=len(task.expected_keywords),
                    ))
                    print(f"    [{task.id}] {latency:.0f}ms | score={hits}/{len(task.expected_keywords)}")
                except Exception as e:
                    self.results.append(ModelBenchmarkResult(
                        model_key=model_key, task_id=task.id, output="",
                        latency_ms=0, error=str(e),
                    ))

        return self._summarise()

    def _summarise(self) -> Dict[str, Any]:
        """Summarise benchmark results per model."""
        summary = {}
        models = set(r.model_key for r in self.results)

        for model in models:
            model_results = [r for r in self.results if r.model_key == model and not r.error]
            if not model_results:
                continue
            avg_latency = sum(r.latency_ms for r in model_results) / len(model_results)
            avg_score = sum(r.keyword_score for r in model_results) / len(model_results)
            summary[model] = {
                "avg_latency_ms": round(avg_latency, 1),
                "avg_quality_score": round(avg_score, 3),
                "tasks_completed": len(model_results),
                "errors": sum(1 for r in self.results if r.model_key == model and r.error),
            }

        return summary

    def print_leaderboard(self):
        """Print a leaderboard of model results."""
        summary = self._summarise()
        if not summary:
            print("No results yet.")
            return

        print("\n📊 MODEL LEADERBOARD")
        print("-" * 65)
        print(f"{'Model':<25} {'Quality':>10} {'Latency':>12} {'Errors':>8}")
        print("-" * 65)

        sorted_models = sorted(
            summary.items(),
            key=lambda x: (-x[1]["avg_quality_score"], x[1]["avg_latency_ms"])
        )
        for model, stats in sorted_models:
            print(f"  {model:<23} {stats['avg_quality_score']:>9.0%} "
                  f"{stats['avg_latency_ms']:>10.0f}ms {stats['errors']:>8}")


# =============================================================================
# 6. Demo
# =============================================================================

import os


def main():
    print("=" * 60)
    print("MODEL ROUTER & BENCHMARK")
    print("=" * 60)

    router = ModelRouter()

    # --- Demo routing decisions ---
    print("\n📌 ROUTING DECISIONS:")
    print("-" * 60)

    test_cases = [
        ("What is 2+2?",                            {}),
        ("Write a Python class for a binary tree",  {}),
        ("Analyse the pros and cons of microservices architecture in depth", {}),
        ("Generate a short poem about autumn",      {}),
        ("What is the capital of France?",          {"privacy": "strict"}),
        ("Help me plan my marketing strategy",      {"budget": "low"}),
    ]

    for query, ctx in test_cases:
        print(f"\n{router.explain(query, ctx)}")

    # --- Demo benchmark (mock LLM) ---
    print("\n📌 BENCHMARK (mock responses):")
    print("-" * 60)

    mock_responses = {
        "llama3.2":    "36. Python was first released in 1991. Yes, transitive. def reverse(s): return s[::-1]",
        "llama3.1:8b": "36. Python: 1991. Yes, all A are C. def reverse(s): return s[::-1]. Retrieval + generation.",
        "qwen2.5:14b": "36. Python was created in 1991. Yes, transitivity. def reverse(s): return s[::-1]. RAG: retrieval + generation.",
    }

    def mock_llm(model_key: str, query: str) -> str:
        return mock_responses.get(model_key, "I don't know.")

    benchmark = ModelBenchmark(llm_caller=mock_llm)
    benchmark.run(model_keys=list(mock_responses.keys()))
    benchmark.print_leaderboard()

    # --- Model registry overview ---
    print("\n📌 MODEL REGISTRY:")
    print("-" * 65)
    print(f"{'Key':<18} {'Name':<22} {'Provider':<12} {'Cost/1K':>8} {'Local':>6}")
    print("-" * 65)
    for key, cfg in MODEL_REGISTRY.items():
        cost = f"${cfg.cost_per_1k_tokens:.5f}" if cfg.cost_per_1k_tokens else "FREE"
        local = "✓" if cfg.is_local else "✗"
        print(f"  {key:<16} {cfg.name:<22} {cfg.provider:<12} {cost:>8} {local:>6}")


if __name__ == "__main__":
    main()
