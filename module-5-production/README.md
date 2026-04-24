# Module 5: Production Readiness

## 🎯 Learning Objectives

By the end of this module, you will:
- Design scalable agent system architectures
- Implement robust error handling and fallback strategies
- Build guardrails and safety mechanisms
- Deploy agents with proper monitoring and observability
- Optimize costs and performance for production workloads

---

## 📚 Module Structure

### Week 9: System Design & Error Handling

| Day | Topic | File |
|-----|-------|------|
| 1 | System Design Patterns | `01-system-design/patterns.py` |
| 2 | Error Handling | `02-error-handling/resilience.py` |
| 3 | Guardrails & Safety | `03-guardrails/guardrails_system.py` |
| 4 | Rate Limiting | `04-rate-limiting/quotas.py` |
| 5 | Testing Strategies | `05-testing/test_strategies.py` |

### Week 10: Deployment & Operations

| Day | Topic | File |
|-----|-------|------|
| 1 | Containerization | `06-deployment/docker_setup.py` |
| 2 | API Design | `07-api-design/fastapi_agent.py` |
| 3 | Monitoring & Logging | `04-monitoring/observability.py` |
| 4 | Cost Optimization | `09-cost-optimization/token_management.py` |
| 5 | CI/CD Pipeline | `10-cicd/pipeline_config.yaml` |

---

## 🏗️ Production Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          LOAD BALANCER                                   │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │
┌────────────────────────────────▼────────────────────────────────────────┐
│                           API GATEWAY                                    │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐                  │
│  │ Rate Limiting│  │    Auth      │  │   Logging    │                  │
│  └──────────────┘  └──────────────┘  └──────────────┘                  │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │
┌────────────────────────────────▼────────────────────────────────────────┐
│                         AGENT SERVICE                                    │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │                      INPUT GUARDRAILS                            │   │
│  │  • Content filtering  • PII detection  • Prompt injection check │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                                 │                                        │
│  ┌─────────────────────────────▼─────────────────────────────────────┐ │
│  │                        AGENT CORE                                  │ │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐          │ │
│  │  │ Planner  │→ │ Executor │→ │Evaluator │→ │ Responder│          │ │
│  │  └──────────┘  └──────────┘  └──────────┘  └──────────┘          │ │
│  └─────────────────────────────┬─────────────────────────────────────┘ │
│                                 │                                        │
│  ┌─────────────────────────────▼─────────────────────────────────────┐ │
│  │                     OUTPUT GUARDRAILS                              │ │
│  │  • Fact verification  • Harmful content check  • PII redaction    │ │
│  └───────────────────────────────────────────────────────────────────┘ │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │
         ┌───────────────────────┼───────────────────────┐
         │                       │                       │
┌────────▼────────┐   ┌─────────▼─────────┐   ┌────────▼────────┐
│   LLM Provider  │   │   Vector Store    │   │   Tool Services │
│  (with fallback)│   │   (with cache)    │   │   (with retry)  │
└─────────────────┘   └───────────────────┘   └─────────────────┘
```

---

## 🔑 Key Production Patterns

### 1. Circuit Breaker
```python
class CircuitBreaker:
    def __init__(self, failure_threshold=5, recovery_timeout=60):
        self.failures = 0
        self.state = "CLOSED"  # CLOSED, OPEN, HALF_OPEN
        
    def call(self, func, *args):
        if self.state == "OPEN":
            raise CircuitOpenError()
        try:
            result = func(*args)
            self.on_success()
            return result
        except Exception as e:
            self.on_failure()
            raise
```

### 2. Retry with Exponential Backoff
```python
@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=4, max=60),
    retry=retry_if_exception_type(RateLimitError)
)
def call_llm(prompt):
    return llm.generate(prompt)
```

### 3. Fallback Chain
```python
def generate_with_fallback(prompt):
    providers = [
        ("gpt-4", openai_client),
        ("claude-3", anthropic_client),
        ("gemini-pro", google_client),
    ]
    
    for model, client in providers:
        try:
            return client.generate(prompt, model=model)
        except Exception as e:
            log.warning(f"{model} failed: {e}")
            continue
    
    raise AllProvidersFailedError()
```

---

## 📊 Observability Stack

| Component | Tool | Purpose |
|-----------|------|---------|
| **Tracing** | LangSmith / Jaeger | Request flow tracking |
| **Metrics** | Prometheus | Performance metrics |
| **Dashboards** | Grafana | Visualization |
| **Logging** | Structured JSON logs | Debugging |
| **Alerting** | PagerDuty / Opsgenie | Incident response |

### Key Metrics to Track
- **Latency**: P50, P95, P99 response times
- **Token Usage**: Input/output tokens per request
- **Error Rate**: Failed requests percentage
- **Cost**: $ per request, daily/monthly spend
- **Quality**: User feedback, hallucination rate

---

## 💰 Cost Optimization Strategies

| Strategy | Savings | Implementation |
|----------|---------|----------------|
| **Caching** | 30-50% | Cache embeddings and common queries |
| **Model Routing** | 20-40% | Use smaller models for simple tasks |
| **Prompt Optimization** | 10-20% | Reduce unnecessary tokens |
| **Batching** | 15-25% | Batch similar requests |
| **Early Termination** | 10-15% | Stop when answer found |

---

## 📁 Files in This Module

```
module-5-production/
├── README.md
├── 01-system-design/
│   ├── patterns.py
│   ├── scalability.md
│   └── architecture_diagrams/
├── 02-error-handling/
│   ├── resilience.py
│   ├── circuit_breaker.py
│   └── fallback_strategies.py
├── 03-guardrails/
│   ├── safety.py
│   ├── input_validation.py
│   ├── output_filtering.py
│   └── pii_detection.py
├── 04-rate-limiting/
│   ├── quotas.py
│   └── token_bucket.py
├── 05-testing/
│   ├── test_strategies.py
│   ├── unit_tests/
│   ├── integration_tests/
│   └── e2e_tests/
├── 06-deployment/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   └── kubernetes/
├── 07-api-design/
│   ├── fastapi_agent.py
│   └── schemas.py
├── 08-monitoring/
│   ├── observability.py
│   ├── metrics.py
│   └── dashboards/
├── 09-cost-optimization/
│   ├── token_management.py
│   ├── caching.py
│   └── model_routing.py
└── 10-cicd/
    ├── github_actions.yml
    └── pipeline_config.yaml
```

---

## ✅ Assignments

1. **Assignment 5.1**: Implement a circuit breaker pattern for LLM calls
2. **Assignment 5.2**: Build input/output guardrails with PII detection
3. **Assignment 5.3**: Create a comprehensive test suite for an agent
4. **Assignment 5.4**: Deploy an agent with monitoring and alerts

---

**Previous Module:** [← Module 4: Advanced Use Cases](../module-4-advanced/)  
**Next Module:** [Module 6: Interview Preparation →](../module-6-interview-prep/)
