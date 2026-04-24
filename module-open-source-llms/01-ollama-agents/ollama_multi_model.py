"""
Module: Open Source LLMs - Ollama Multi-Model Routing
======================================================

Route different tasks to the best local model:
- Fast simple tasks  → llama3.2 (3B)
- Complex reasoning  → qwen2.5:14b
- Code tasks         → codellama:7b or qwen2.5-coder
- Long context       → llama3.1:8b (128K window)
- Structured output  → mistral:7b (strong JSON)
"""

import json
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False
    print("Install: pip install ollama")


# =============================================================================
# 1. Task Classification
# =============================================================================

class TaskType(Enum):
    SIMPLE      = "simple"       # short Q&A, facts
    REASONING   = "reasoning"    # multi-step, logic
    CODE        = "code"         # programming
    CREATIVE    = "creative"     # writing, brainstorming
    STRUCTURED  = "structured"   # JSON output
    LONG_CTX    = "long_context" # large document processing


CODE_KEYWORDS = {"code","function","class","python","javascript","debug","bug","implement","algorithm","sql","api","script"}
REASON_KEYWORDS = {"analyze","analyse","compare","explain why","step by step","pros and cons","evaluate","design","strategy"}


def classify_task(query: str, context_len: int = 0) -> Tuple[TaskType, float]:
    """
    Classify a query into a TaskType.
    Returns (task_type, confidence 0-1).
    """
    q = query.lower()
    words = set(q.split())

    if context_len > 8000:
        return TaskType.LONG_CTX, 0.9

    code_hits = words & CODE_KEYWORDS
    if code_hits or any(k in q for k in ("def ", "class ", "import ", "```", "function(", "<html")):
        return TaskType.CODE, min(1.0, 0.5 + len(code_hits) * 0.15)

    if "json" in q or "structured" in q or q.strip().startswith("{"):
        return TaskType.STRUCTURED, 0.8

    reason_hits = words & REASON_KEYWORDS
    if reason_hits or len(query) > 200:
        return TaskType.REASONING, min(1.0, 0.5 + len(reason_hits) * 0.1)

    creative_triggers = ["write a", "create a story", "poem", "imagine", "brainstorm"]
    if any(t in q for t in creative_triggers):
        return TaskType.CREATIVE, 0.75

    return TaskType.SIMPLE, 0.8


# =============================================================================
# 2. Model Capabilities Registry
# =============================================================================

@dataclass
class LocalModel:
    ollama_name: str         # name used in ollama.chat()
    display_name: str
    strengths: List[TaskType]
    context_window: int = 32768
    avg_tokens_per_sec: float = 30.0
    ram_gb: float = 8.0
    priority: int = 0        # higher = preferred when tied


# Ordered by priority within each task type
LOCAL_MODELS: List[LocalModel] = [
    LocalModel("llama3.2",          "Llama 3.2 3B",     [TaskType.SIMPLE, TaskType.CREATIVE],  128_000, 60,  4,  0),
    LocalModel("llama3.1:8b",       "Llama 3.1 8B",     [TaskType.SIMPLE, TaskType.REASONING, TaskType.LONG_CTX], 128_000, 30, 8, 1),
    LocalModel("qwen2.5:14b",       "Qwen 2.5 14B",     [TaskType.REASONING, TaskType.CODE, TaskType.STRUCTURED], 128_000, 15, 16, 2),
    LocalModel("codellama:7b",      "CodeLlama 7B",     [TaskType.CODE],                        16_384, 35,  8,  2),
    LocalModel("mistral:7b",        "Mistral 7B",       [TaskType.STRUCTURED, TaskType.SIMPLE], 32_768, 35,  8,  1),
    LocalModel("phi3:mini",         "Phi-3 Mini",       [TaskType.SIMPLE],                     128_000, 70,  4,  0),
    LocalModel("deepseek-r1:8b",    "DeepSeek-R1 8B",   [TaskType.REASONING],                   64_000, 25,  8,  1),
    LocalModel("qwen2.5-coder:7b",  "Qwen2.5-Coder 7B", [TaskType.CODE],                       128_000, 35,  8,  3),
]


# =============================================================================
# 3. Multi-Model Router
# =============================================================================

@dataclass
class RoutingDecision:
    model: LocalModel
    task_type: TaskType
    confidence: float
    reason: str
    fallback: Optional[LocalModel] = None


class OllamaMultiModelRouter:
    """
    Routes queries to the best available local Ollama model.

    Features:
    - Auto-detects which models are installed
    - Falls back gracefully to available models
    - Caches availability checks (refreshed every 60s)
    """

    def __init__(self, models: List[LocalModel] = None):
        self.models = models or LOCAL_MODELS
        self._available: Optional[List[str]] = None
        self._last_check: float = 0.0
        self._check_interval = 60.0  # seconds

    def _get_available(self) -> List[str]:
        """Return names of locally installed Ollama models."""
        now = time.monotonic()
        if self._available is not None and (now - self._last_check) < self._check_interval:
            return self._available

        if not OLLAMA_AVAILABLE:
            self._available = []
            return []

        try:
            raw = ollama.Client().list().get("models", [])
            self._available = [m["name"].split(":")[0] for m in raw]
        except Exception:
            self._available = []

        self._last_check = now
        return self._available

    def _is_available(self, model: LocalModel) -> bool:
        available = self._get_available()
        name = model.ollama_name.split(":")[0]
        return any(name in a for a in available)

    def route(self, query: str, context_len: int = 0) -> RoutingDecision:
        """Select the best model for the query."""
        task_type, confidence = classify_task(query, context_len)
        available_names = self._get_available()

        # Rank candidates: available models that support the task type
        candidates = [
            m for m in self.models
            if task_type in m.strengths and self._is_available(m)
        ]

        if candidates:
            # Sort by priority desc
            candidates.sort(key=lambda m: m.priority, reverse=True)
            primary = candidates[0]
            fallback = candidates[1] if len(candidates) > 1 else None
            reason = f"Best for {task_type.value} tasks (priority={primary.priority})"
        else:
            # No ideal model available — pick any available model
            any_available = [m for m in self.models if self._is_available(m)]
            if not any_available:
                # Nothing installed — use first model anyway (will error gracefully)
                primary = self.models[0]
                fallback = None
                reason = "No models installed — using default (run: ollama pull llama3.2)"
            else:
                any_available.sort(key=lambda m: m.priority, reverse=True)
                primary = any_available[0]
                fallback = any_available[1] if len(any_available) > 1 else None
                reason = f"No specialised model for {task_type.value}; using best available"

        return RoutingDecision(
            model=primary,
            task_type=task_type,
            confidence=confidence,
            reason=reason,
            fallback=fallback,
        )


# =============================================================================
# 4. Multi-Model Agent
# =============================================================================

@dataclass
class ModelResponse:
    content: str
    model_used: str
    task_type: str
    tokens_per_second: float
    total_duration_ms: float
    routing_reason: str


class OllamaMultiModelAgent:
    """
    Agent that automatically selects the best local model per request.

    Each query is:
    1. Classified by task type
    2. Routed to the best available model
    3. Executed with fallback on failure
    """

    SYSTEM_PROMPTS: Dict[TaskType, str] = {
        TaskType.SIMPLE:    "You are a helpful assistant. Answer concisely.",
        TaskType.REASONING: "You are an expert analyst. Think step by step before answering.",
        TaskType.CODE:      "You are an expert programmer. Write clean, well-commented code.",
        TaskType.CREATIVE:  "You are a creative writer. Be imaginative and engaging.",
        TaskType.STRUCTURED:"You are a data extraction assistant. Always respond with valid JSON.",
        TaskType.LONG_CTX:  "You are a document analyst. Be thorough and cite specific passages.",
    }

    def __init__(self, verbose: bool = True):
        if not OLLAMA_AVAILABLE:
            raise ImportError("pip install ollama")
        self.router = OllamaMultiModelRouter()
        self.client = ollama.Client()
        self.verbose = verbose

    def run(self, query: str, context: str = "", json_mode: bool = False) -> ModelResponse:
        """
        Run a query using the best available model.

        Args:
            query:    The user's question or task
            context:  Optional extra context (documents, code, etc.)
            json_mode: Force structured JSON output
        """
        full_input = f"{context}\n\n{query}".strip() if context else query
        decision = self.router.route(full_input, context_len=len(context))

        if self.verbose:
            print(f"🔀 Routing: {decision.task_type.value} → {decision.model.display_name}")
            print(f"   Reason: {decision.reason}")

        system = self.SYSTEM_PROMPTS.get(decision.task_type, "You are a helpful assistant.")
        options: Dict[str, Any] = {"temperature": 0.3 if decision.task_type == TaskType.CODE else 0.7}

        if json_mode or decision.task_type == TaskType.STRUCTURED:
            options["format"] = "json"

        # Try primary model, then fallback
        for attempt, model in enumerate([decision.model, decision.fallback]):
            if model is None:
                break
            try:
                start = time.time()
                response = self.client.chat(
                    model=model.ollama_name,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user",   "content": full_input},
                    ],
                    options=options,
                )
                elapsed_ms = (time.time() - start) * 1000
                eval_count = response.get("eval_count", 0)
                total_ns   = response.get("total_duration", 1)
                tps = eval_count / (total_ns / 1e9) if total_ns else 0

                if self.verbose and attempt > 0:
                    print(f"   ⚠️  Primary failed, used fallback: {model.display_name}")

                return ModelResponse(
                    content=response["message"]["content"],
                    model_used=model.ollama_name,
                    task_type=decision.task_type.value,
                    tokens_per_second=tps,
                    total_duration_ms=elapsed_ms,
                    routing_reason=decision.reason,
                )
            except Exception as e:
                if self.verbose:
                    print(f"   ❌ {model.display_name} failed: {e}")
                if attempt == 0 and decision.fallback:
                    continue
                return ModelResponse(
                    content=f"Error: {e}",
                    model_used=model.ollama_name if model else "none",
                    task_type=decision.task_type.value,
                    tokens_per_second=0,
                    total_duration_ms=0,
                    routing_reason=f"All models failed: {e}",
                )

        return ModelResponse(
            content="No models available. Run: ollama pull llama3.2",
            model_used="none", task_type="none",
            tokens_per_second=0, total_duration_ms=0,
            routing_reason="No models installed",
        )

    def batch(self, queries: List[str]) -> List[ModelResponse]:
        """Run multiple queries, each routed to the best model."""
        return [self.run(q) for q in queries]


# =============================================================================
# 5. Model Cascade (try models in quality order until threshold met)
# =============================================================================

class ModelCascade:
    """
    Try models from cheapest/fastest to best.
    Stop when output meets quality threshold.

    Useful for: cost reduction while maintaining quality floor.
    """

    def __init__(self, cascade_order: List[str] = None):
        if not OLLAMA_AVAILABLE:
            raise ImportError("pip install ollama")
        self.cascade = cascade_order or ["llama3.2", "llama3.1:8b", "qwen2.5:14b"]
        self.client = ollama.Client()
        self._available = [m["name"].split(":")[0]
                           for m in self.client.list().get("models", [])]

    def _score_output(self, output: str, query: str) -> float:
        """Heuristic quality score 0-1."""
        if len(output) < 20:
            return 0.1
        # Very basic: longer and contains query keywords = higher score
        query_words = set(query.lower().split())
        output_words = set(output.lower().split())
        overlap = len(query_words & output_words) / max(len(query_words), 1)
        length_score = min(1.0, len(output) / 500)
        return min(1.0, overlap * 0.4 + length_score * 0.6)

    def run(
        self,
        query: str,
        quality_threshold: float = 0.6,
        system: str = "You are a helpful assistant.",
    ) -> Tuple[str, str, float]:
        """
        Run query through cascade.
        Returns (answer, model_used, quality_score).
        """
        available_cascade = [m for m in self.cascade
                             if any(m.split(":")[0] in a for a in self._available)]

        if not available_cascade:
            return "No models available.", "none", 0.0

        for model_name in available_cascade:
            try:
                resp = self.client.chat(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user",   "content": query},
                    ],
                    options={"temperature": 0.5},
                )
                output = resp["message"]["content"]
                score = self._score_output(output, query)

                if score >= quality_threshold:
                    return output, model_name, score
            except Exception:
                continue

        # Return best attempt from last model
        return output, model_name, score


# =============================================================================
# 6. Demo
# =============================================================================

def main():
    print("=" * 60)
    print("OLLAMA MULTI-MODEL ROUTING")
    print("=" * 60)

    if not OLLAMA_AVAILABLE:
        print("Install: pip install ollama")
        return

    try:
        client = ollama.Client()
        available = [m["name"] for m in client.list().get("models", [])]
    except Exception:
        available = []

    print(f"\nInstalled models: {available or ['(none)']}")
    if not available:
        print("\nPull models to start:")
        for name, info in [("llama3.2", "3B fast"), ("llama3.1:8b", "8B balanced"), ("qwen2.5:14b", "14B best")]:
            print(f"  ollama pull {name}   # {info}")
        return

    # Show routing decisions (no LLM calls)
    router = OllamaMultiModelRouter()
    print("\n📌 ROUTING DECISIONS (no LLM call):")
    print("-" * 50)

    test_queries = [
        ("What is 2+2?",                             0),
        ("Write a Python function to sort a list",   0),
        ("Analyse the pros and cons of microservices in depth", 0),
        ("Return user data as JSON with name and age fields", 0),
        ("Process this 10,000 word document...",     15000),
    ]

    for query, ctx_len in test_queries:
        decision = router.route(query, ctx_len)
        print(f"  Query: {query[:45]:<45}")
        print(f"         → {decision.model.display_name} [{decision.task_type.value}] {decision.reason[:40]}")

    # Run multi-model agent
    print("\n📌 MULTI-MODEL AGENT (live calls):")
    print("-" * 50)

    agent = OllamaMultiModelAgent(verbose=True)

    demo_queries = [
        ("What is the capital of France?",    ""),
        ("Write a Python fibonacci function", ""),
    ]

    for query, ctx in demo_queries[:1]:  # Run just first to keep demo short
        print(f"\nQuery: {query}")
        response = agent.run(query, context=ctx)
        print(f"Answer: {response.content[:200]}")
        print(f"Stats:  {response.model_used} | {response.tokens_per_second:.1f} tok/s | {response.total_duration_ms:.0f}ms")

    # Cascade demo
    print("\n📌 MODEL CASCADE:")
    print("-" * 50)
    cascade = ModelCascade()
    answer, model, score = cascade.run("What is machine learning?", quality_threshold=0.5)
    print(f"Answer ({model}, score={score:.2f}): {answer[:150]}")


if __name__ == "__main__":
    main()
