# Model Comparison & Intelligent Routing

## Why Model Routing Matters

Not every task needs the best (and most expensive) model. Intelligent routing sends each request to the model best suited for it — balancing quality, cost, and latency.

```
WITHOUT ROUTING:
  All requests → GPT-4o
  Cost: $0.005/1K input tokens
  Simple question: "What is 2+2?" → $0.0002 (wasteful)
  
WITH ROUTING:
  Simple question → phi3:mini (free) → $0.00
  Code generation → codellama:13b (free) → $0.00
  Complex reasoning → GPT-4o → $0.0020
  
Savings: 70-90% on typical workloads
```

---

## 1. Task Complexity Classification

The first step in routing is classifying the incoming task:

### Complexity Signals

```python
SIMPLE (route to small/free model):
  - Single factual question
  - Simple math
  - Format transformation (JSON → CSV)
  - Template filling
  - Summarisation of short text
  Example: "What is the capital of France?"

MEDIUM (route to mid-tier model):
  - Multi-step reasoning
  - Code generation < 50 lines
  - Document summarisation
  - Data analysis with simple calculations
  Example: "Write a Python function to sort a list of dicts"

COMPLEX (route to large/capable model):
  - Multi-step planning
  - Code architecture design
  - Long-form analysis
  - Scientific reasoning
  - Context-dependent multi-turn tasks
  Example: "Design a microservices architecture for an e-commerce platform"
```

### Signal-Based Classifier

```python
@dataclass
class TaskSignals:
    word_count: int
    has_code_request: bool
    has_math: bool
    requires_reasoning: bool
    has_multiple_questions: bool
    requires_creativity: bool
    is_simple_factual: bool
    context_length: int

def classify_complexity(query: str) -> str:
    signals = extract_signals(query)
    
    # Simple: short, factual, no reasoning required
    if (signals.word_count < 20 and
        signals.is_simple_factual and
        not signals.has_code_request and
        not signals.requires_reasoning):
        return "simple"
    
    # Complex: multi-step, creative, or requires deep reasoning
    if (signals.requires_reasoning or
        signals.has_multiple_questions or
        signals.context_length > 5000 or
        signals.requires_creativity):
        return "complex"
    
    return "medium"
```

---

## 2. Model Registry

A model registry stores capabilities, costs, and routing rules:

```python
@dataclass
class ModelCapabilities:
    name: str
    provider: str           # "local", "openai", "anthropic"
    context_window: int
    strengths: List[str]    # ["code", "reasoning", "math"]
    weaknesses: List[str]
    speed: str              # "fast", "medium", "slow"
    cost_per_1k_tokens: float  # 0.0 for local models
    avg_latency_ms: int
    quality_score: float    # 0-1 (benchmark-based)

MODEL_REGISTRY = {
    "phi3:mini": ModelCapabilities(
        name="phi3:mini",
        provider="local",
        context_window=4096,
        strengths=["simple_qa", "short_summaries", "fast_response"],
        weaknesses=["complex_reasoning", "long_context"],
        speed="fast",
        cost_per_1k_tokens=0.0,
        avg_latency_ms=200,
        quality_score=0.65
    ),
    "llama3.1:8b": ModelCapabilities(
        name="llama3.1:8b",
        provider="local",
        context_window=32768,
        strengths=["general", "code", "reasoning", "rag"],
        weaknesses=["very_complex_reasoning"],
        speed="medium",
        cost_per_1k_tokens=0.0,
        avg_latency_ms=600,
        quality_score=0.78
    ),
    "gpt-4o-mini": ModelCapabilities(
        name="gpt-4o-mini",
        provider="openai",
        context_window=128000,
        strengths=["general", "code", "fast_cloud"],
        weaknesses=["deep_reasoning"],
        speed="fast",
        cost_per_1k_tokens=0.00015,
        avg_latency_ms=500,
        quality_score=0.82
    ),
    "gpt-4o": ModelCapabilities(
        name="gpt-4o",
        provider="openai",
        context_window=128000,
        strengths=["complex_reasoning", "code", "analysis", "vision"],
        weaknesses=["cost"],
        speed="medium",
        cost_per_1k_tokens=0.005,
        avg_latency_ms=2000,
        quality_score=0.96
    ),
}
```

---

## 3. Routing Rules Engine

```python
class ModelRouter:
    def __init__(self, registry: dict, prefer_local: bool = True):
        self.registry = registry
        self.prefer_local = prefer_local
    
    def select_model(
        self,
        query: str,
        context_length: int = 0,
        requires_privacy: bool = False,
        max_cost_per_1k: float = 0.01,
        required_capabilities: List[str] = None
    ) -> str:
        """Select the best model for the given constraints."""
        
        complexity = classify_complexity(query)
        candidates = self._filter_candidates(
            complexity,
            context_length,
            requires_privacy,
            max_cost_per_1k,
            required_capabilities
        )
        
        if not candidates:
            return "gpt-4o"  # Fallback to best model
        
        # Score candidates
        scored = []
        for model_name, model in candidates.items():
            score = self._score_model(model, complexity, context_length)
            scored.append((model_name, score))
        
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[0][0]
    
    def _filter_candidates(
        self,
        complexity: str,
        context_length: int,
        requires_privacy: bool,
        max_cost: float,
        required_capabilities: List[str]
    ) -> dict:
        candidates = {}
        
        for name, model in self.registry.items():
            # Privacy filter: exclude cloud models
            if requires_privacy and model.provider != "local":
                continue
            
            # Cost filter
            if model.cost_per_1k_tokens > max_cost:
                continue
            
            # Context window filter
            if model.context_window < context_length + 500:
                continue
            
            # Required capabilities
            if required_capabilities:
                if not all(cap in model.strengths for cap in required_capabilities):
                    continue
            
            candidates[name] = model
        
        return candidates
    
    def _score_model(
        self,
        model: ModelCapabilities,
        complexity: str,
        context_length: int
    ) -> float:
        """Score a model for a given task. Higher = better."""
        score = model.quality_score
        
        # Penalise slow models for simple tasks
        if complexity == "simple" and model.speed == "slow":
            score -= 0.2
        
        # Prefer local models (reduce cost)
        if self.prefer_local and model.provider == "local":
            score += 0.1
        
        # Penalise if context window is barely sufficient
        if model.context_window < context_length * 2:
            score -= 0.1
        
        return score
```

---

## 4. Benchmarking Models

Make informed routing decisions with actual benchmark data:

```python
BENCHMARK_TASKS = [
    {"id": "factual_1", "query": "What is the capital of Japan?", 
     "expected": "Tokyo", "type": "factual"},
    {"id": "code_1", "query": "Write a Python function to reverse a string",
     "expected_contains": ["def", "return", "::-1"],  "type": "code"},
    {"id": "reasoning_1", "query": "If all A are B, and all B are C, are all A C?",
     "expected": "yes", "type": "reasoning"},
    # ... more tasks
]

def benchmark_model(model_name: str, tasks: list) -> dict:
    results = []
    
    for task in tasks:
        start = time.time()
        response = run_inference(model_name, task["query"])
        latency = (time.time() - start) * 1000
        
        # Check correctness
        if "expected" in task:
            correct = task["expected"].lower() in response.lower()
        elif "expected_contains" in task:
            correct = all(e in response for e in task["expected_contains"])
        else:
            correct = None  # Requires human evaluation
        
        results.append({
            "task_id": task["id"],
            "type": task["type"],
            "correct": correct,
            "latency_ms": latency,
            "response_length": len(response)
        })
    
    # Aggregate
    by_type = {}
    for task_type in set(r["type"] for r in results):
        type_results = [r for r in results if r["type"] == task_type]
        correct_results = [r for r in type_results if r["correct"] is not None]
        
        by_type[task_type] = {
            "accuracy": sum(r["correct"] for r in correct_results) / len(correct_results) if correct_results else None,
            "avg_latency_ms": sum(r["latency_ms"] for r in type_results) / len(type_results)
        }
    
    return {
        "model": model_name,
        "overall_accuracy": sum(r["correct"] for r in results if r["correct"] is not None) / len([r for r in results if r["correct"] is not None]),
        "avg_latency_ms": sum(r["latency_ms"] for r in results) / len(results),
        "by_type": by_type
    }
```

---

## 5. Leaderboard and Update Strategy

```python
class ModelLeaderboard:
    """
    Live leaderboard that updates routing decisions based on observed performance.
    """
    def __init__(self):
        self.scores: Dict[str, Dict[str, float]] = {}  # model → {task_type: score}
        self.observations = []
    
    def record_observation(
        self,
        model: str,
        task_type: str,
        quality_score: float,
        latency_ms: float
    ):
        """Record a real-world performance observation."""
        self.observations.append({
            "model": model,
            "task_type": task_type,
            "quality": quality_score,
            "latency": latency_ms,
            "timestamp": time.time()
        })
        
        # Update running average
        if model not in self.scores:
            self.scores[model] = {}
        
        current = self.scores[model].get(task_type, quality_score)
        # Exponential moving average (recent observations weighted more)
        self.scores[model][task_type] = 0.9 * current + 0.1 * quality_score
    
    def get_best_model_for_task(self, task_type: str) -> str:
        """Return model with highest score for this task type."""
        candidates = {
            model: scores.get(task_type, 0.5)
            for model, scores in self.scores.items()
        }
        return max(candidates, key=lambda m: candidates[m])
```

---

## 6. Interview Questions

**Q: How do you build a model routing system that improves over time?**
A: Combine static rules (complexity classifier, context length, privacy requirements) with a dynamic leaderboard that tracks real-world performance per task type. Use LLM-as-judge to score sampled responses, feed scores back into the router via exponential moving average. Over time, the router learns which models actually perform best for which tasks in your specific use case.

**Q: What signals do you use to classify task complexity?**
A: Input length, presence of code/math keywords, number of questions, explicit reasoning requirements ("explain", "analyse", "compare"), context length from previous conversation, and whether the task requires creativity. A lightweight classifier (or even rule-based) that runs in <5ms is sufficient.

**Q: How do you handle the case where your local model produces poor quality results?**
A: Confidence-based escalation: score the local model's response (LLM-as-judge, length check, format validation) and if confidence falls below a threshold, escalate to a cloud model. Log the escalation for analysis — if escalation rate for a task type exceeds 20%, that task type should be routed to cloud by default.
