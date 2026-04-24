"""
Module 5.4: Observability & Monitoring
======================================

Production monitoring for AI agents:
- Structured logging
- Metrics collection (Prometheus)
- Distributed tracing
- Alerting rules
- Dashboard setup
"""

import os
import time
import json
import logging
from typing import Dict, Any, Optional, List, Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from functools import wraps
from contextlib import contextmanager
import threading
import uuid

# For production, you would use:
# from prometheus_client import Counter, Histogram, Gauge, start_http_server
# from opentelemetry import trace
# from opentelemetry.sdk.trace import TracerProvider


# =============================================================================
# 1. Structured Logging
# =============================================================================

class LogLevel(Enum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


@dataclass
class LogEntry:
    """Structured log entry."""
    timestamp: datetime
    level: LogLevel
    message: str
    agent_id: Optional[str] = None
    trace_id: Optional[str] = None
    span_id: Optional[str] = None
    user_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_json(self) -> str:
        return json.dumps({
            "timestamp": self.timestamp.isoformat(),
            "level": self.level.value,
            "message": self.message,
            "agent_id": self.agent_id,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "user_id": self.user_id,
            **self.metadata
        })


class AgentLogger:
    """
    Structured logger for AI agents.
    
    Features:
    - JSON-formatted logs
    - Automatic context injection
    - Log levels
    - Async-safe
    """
    
    def __init__(self, agent_id: str):
        self.agent_id = agent_id
        self.handlers: List[Callable[[LogEntry], None]] = []
        self._context = threading.local()
        
        # Default console handler
        self.add_handler(self._console_handler)
    
    def add_handler(self, handler: Callable[[LogEntry], None]):
        """Add a log handler."""
        self.handlers.append(handler)
    
    def set_context(self, **kwargs):
        """Set context for subsequent logs."""
        if not hasattr(self._context, 'data'):
            self._context.data = {}
        self._context.data.update(kwargs)
    
    def clear_context(self):
        """Clear the context."""
        self._context.data = {}
    
    def _log(self, level: LogLevel, message: str, **kwargs):
        """Internal logging method."""
        context = getattr(self._context, 'data', {})
        
        entry = LogEntry(
            timestamp=datetime.now(),
            level=level,
            message=message,
            agent_id=self.agent_id,
            trace_id=context.get('trace_id'),
            span_id=context.get('span_id'),
            user_id=context.get('user_id'),
            metadata={**context, **kwargs}
        )
        
        for handler in self.handlers:
            try:
                handler(entry)
            except Exception as e:
                print(f"Log handler error: {e}")
    
    def _console_handler(self, entry: LogEntry):
        """Default console handler."""
        print(entry.to_json())
    
    def debug(self, message: str, **kwargs):
        self._log(LogLevel.DEBUG, message, **kwargs)
    
    def info(self, message: str, **kwargs):
        self._log(LogLevel.INFO, message, **kwargs)
    
    def warning(self, message: str, **kwargs):
        self._log(LogLevel.WARNING, message, **kwargs)
    
    def error(self, message: str, **kwargs):
        self._log(LogLevel.ERROR, message, **kwargs)
    
    def critical(self, message: str, **kwargs):
        self._log(LogLevel.CRITICAL, message, **kwargs)


# =============================================================================
# 2. Metrics Collection
# =============================================================================

class MetricType(Enum):
    COUNTER = "counter"
    GAUGE = "gauge"
    HISTOGRAM = "histogram"


@dataclass
class Metric:
    """A metric measurement."""
    name: str
    type: MetricType
    value: float
    labels: Dict[str, str] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)


class MetricsCollector:
    """
    Collects and exposes metrics for monitoring.
    
    In production, integrate with Prometheus:
    - Counter: Monotonically increasing values
    - Gauge: Values that can go up or down
    - Histogram: Distribution of values
    """
    
    def __init__(self):
        self._counters: Dict[str, float] = {}
        self._gauges: Dict[str, float] = {}
        self._histograms: Dict[str, List[float]] = {}
        self._lock = threading.Lock()
    
    def _get_key(self, name: str, labels: Dict[str, str]) -> str:
        """Generate a unique key for a metric with labels."""
        label_str = ",".join(f"{k}={v}" for k, v in sorted(labels.items()))
        return f"{name}{{{label_str}}}" if label_str else name
    
    def inc_counter(self, name: str, value: float = 1, labels: Dict[str, str] = None):
        """Increment a counter metric."""
        key = self._get_key(name, labels or {})
        with self._lock:
            self._counters[key] = self._counters.get(key, 0) + value
    
    def set_gauge(self, name: str, value: float, labels: Dict[str, str] = None):
        """Set a gauge metric."""
        key = self._get_key(name, labels or {})
        with self._lock:
            self._gauges[key] = value
    
    def observe_histogram(self, name: str, value: float, labels: Dict[str, str] = None):
        """Record a histogram observation."""
        key = self._get_key(name, labels or {})
        with self._lock:
            if key not in self._histograms:
                self._histograms[key] = []
            self._histograms[key].append(value)
    
    def get_all_metrics(self) -> Dict[str, Any]:
        """Get all current metrics."""
        with self._lock:
            histogram_stats = {}
            for key, values in self._histograms.items():
                if values:
                    sorted_vals = sorted(values)
                    histogram_stats[key] = {
                        "count": len(values),
                        "sum": sum(values),
                        "mean": sum(values) / len(values),
                        "p50": sorted_vals[len(sorted_vals) // 2],
                        "p95": sorted_vals[int(len(sorted_vals) * 0.95)],
                        "p99": sorted_vals[int(len(sorted_vals) * 0.99)],
                    }
            
            return {
                "counters": dict(self._counters),
                "gauges": dict(self._gauges),
                "histograms": histogram_stats
            }


# Standard agent metrics
class AgentMetrics:
    """Pre-defined metrics for AI agents."""
    
    def __init__(self, collector: MetricsCollector = None):
        self.collector = collector or MetricsCollector()
    
    def record_request(self, agent_id: str, status: str = "success"):
        """Record an agent request."""
        self.collector.inc_counter(
            "agent_requests_total",
            labels={"agent_id": agent_id, "status": status}
        )
    
    def record_latency(self, agent_id: str, latency_ms: float):
        """Record request latency."""
        self.collector.observe_histogram(
            "agent_request_latency_ms",
            latency_ms,
            labels={"agent_id": agent_id}
        )
    
    def record_tokens(self, agent_id: str, input_tokens: int, output_tokens: int):
        """Record token usage."""
        self.collector.inc_counter(
            "agent_tokens_total",
            input_tokens,
            labels={"agent_id": agent_id, "type": "input"}
        )
        self.collector.inc_counter(
            "agent_tokens_total",
            output_tokens,
            labels={"agent_id": agent_id, "type": "output"}
        )
    
    def record_tool_call(self, agent_id: str, tool_name: str, success: bool):
        """Record a tool call."""
        self.collector.inc_counter(
            "agent_tool_calls_total",
            labels={
                "agent_id": agent_id,
                "tool": tool_name,
                "status": "success" if success else "failure"
            }
        )
    
    def set_active_agents(self, count: int):
        """Set the number of active agents."""
        self.collector.set_gauge("active_agents", count)
    
    def record_error(self, agent_id: str, error_type: str):
        """Record an error."""
        self.collector.inc_counter(
            "agent_errors_total",
            labels={"agent_id": agent_id, "error_type": error_type}
        )


# =============================================================================
# 3. Distributed Tracing
# =============================================================================

@dataclass
class Span:
    """A span in a distributed trace."""
    trace_id: str
    span_id: str
    parent_span_id: Optional[str]
    name: str
    start_time: datetime
    end_time: Optional[datetime] = None
    status: str = "OK"
    attributes: Dict[str, Any] = field(default_factory=dict)
    events: List[Dict[str, Any]] = field(default_factory=list)
    
    @property
    def duration_ms(self) -> Optional[float]:
        if self.end_time:
            return (self.end_time - self.start_time).total_seconds() * 1000
        return None
    
    def add_event(self, name: str, attributes: Dict[str, Any] = None):
        """Add an event to the span."""
        self.events.append({
            "name": name,
            "timestamp": datetime.now().isoformat(),
            "attributes": attributes or {}
        })
    
    def set_attribute(self, key: str, value: Any):
        """Set a span attribute."""
        self.attributes[key] = value
    
    def to_dict(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "name": self.name,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "attributes": self.attributes,
            "events": self.events
        }


class Tracer:
    """
    Distributed tracing for agent workflows.
    
    In production, integrate with OpenTelemetry/Jaeger.
    """
    
    def __init__(self, service_name: str):
        self.service_name = service_name
        self._current_span = threading.local()
        self._spans: List[Span] = []
        self._lock = threading.Lock()
    
    def _generate_id(self) -> str:
        return uuid.uuid4().hex[:16]
    
    @contextmanager
    def start_span(self, name: str, attributes: Dict[str, Any] = None):
        """Start a new span."""
        parent = getattr(self._current_span, 'span', None)
        
        span = Span(
            trace_id=parent.trace_id if parent else self._generate_id(),
            span_id=self._generate_id(),
            parent_span_id=parent.span_id if parent else None,
            name=name,
            start_time=datetime.now(),
            attributes={"service": self.service_name, **(attributes or {})}
        )
        
        self._current_span.span = span
        
        try:
            yield span
            span.status = "OK"
        except Exception as e:
            span.status = "ERROR"
            span.set_attribute("error.message", str(e))
            span.set_attribute("error.type", type(e).__name__)
            raise
        finally:
            span.end_time = datetime.now()
            with self._lock:
                self._spans.append(span)
            self._current_span.span = parent
    
    def get_current_span(self) -> Optional[Span]:
        """Get the current active span."""
        return getattr(self._current_span, 'span', None)
    
    def get_traces(self) -> Dict[str, List[Span]]:
        """Get all traces grouped by trace_id."""
        traces = {}
        with self._lock:
            for span in self._spans:
                if span.trace_id not in traces:
                    traces[span.trace_id] = []
                traces[span.trace_id].append(span)
        return traces


def traced(tracer: Tracer, name: str = None):
    """Decorator to automatically trace a function."""
    def decorator(func):
        span_name = name or func.__name__
        
        @wraps(func)
        def wrapper(*args, **kwargs):
            with tracer.start_span(span_name) as span:
                span.set_attribute("function", func.__name__)
                result = func(*args, **kwargs)
                return result
        
        return wrapper
    return decorator


# =============================================================================
# 4. Alerting
# =============================================================================

class AlertSeverity(Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class Alert:
    """An alert triggered by a rule."""
    name: str
    severity: AlertSeverity
    message: str
    timestamp: datetime = field(default_factory=datetime.now)
    labels: Dict[str, str] = field(default_factory=dict)
    resolved: bool = False


@dataclass
class AlertRule:
    """A rule that triggers alerts."""
    name: str
    condition: Callable[[Dict[str, Any]], bool]
    severity: AlertSeverity
    message_template: str
    cooldown_seconds: int = 300
    
    last_triggered: Optional[datetime] = None


class AlertManager:
    """
    Manages alerting rules and notifications.
    
    In production, integrate with PagerDuty, Slack, etc.
    """
    
    def __init__(self):
        self.rules: List[AlertRule] = []
        self.alerts: List[Alert] = []
        self.handlers: List[Callable[[Alert], None]] = []
    
    def add_rule(self, rule: AlertRule):
        """Add an alerting rule."""
        self.rules.append(rule)
    
    def add_handler(self, handler: Callable[[Alert], None]):
        """Add an alert handler (e.g., send to Slack)."""
        self.handlers.append(handler)
    
    def check_rules(self, metrics: Dict[str, Any]):
        """Check all rules against current metrics."""
        for rule in self.rules:
            if rule.last_triggered:
                elapsed = (datetime.now() - rule.last_triggered).total_seconds()
                if elapsed < rule.cooldown_seconds:
                    continue
            
            try:
                if rule.condition(metrics):
                    self._trigger_alert(rule, metrics)
            except Exception as e:
                print(f"Alert rule evaluation error: {e}")
    
    def _trigger_alert(self, rule: AlertRule, metrics: Dict[str, Any]):
        """Trigger an alert from a rule."""
        alert = Alert(
            name=rule.name,
            severity=rule.severity,
            message=rule.message_template.format(**metrics)
        )
        
        self.alerts.append(alert)
        rule.last_triggered = datetime.now()
        
        for handler in self.handlers:
            try:
                handler(alert)
            except Exception as e:
                print(f"Alert handler error: {e}")
    
    def get_active_alerts(self) -> List[Alert]:
        """Get all unresolved alerts."""
        return [a for a in self.alerts if not a.resolved]


def create_standard_alert_rules() -> List[AlertRule]:
    """Create standard alerting rules for agents."""
    return [
        AlertRule(
            name="high_error_rate",
            condition=lambda m: m.get("error_rate", 0) > 0.05,
            severity=AlertSeverity.ERROR,
            message_template="Error rate is {error_rate:.1%}, above 5% threshold"
        ),
        AlertRule(
            name="high_latency",
            condition=lambda m: m.get("p95_latency_ms", 0) > 10000,
            severity=AlertSeverity.WARNING,
            message_template="P95 latency is {p95_latency_ms}ms, above 10s threshold"
        ),
        AlertRule(
            name="token_budget_exceeded",
            condition=lambda m: m.get("daily_tokens", 0) > m.get("token_budget", float("inf")),
            severity=AlertSeverity.WARNING,
            message_template="Daily token usage ({daily_tokens}) exceeded budget ({token_budget})"
        ),
        AlertRule(
            name="agent_down",
            condition=lambda m: m.get("active_agents", 1) == 0,
            severity=AlertSeverity.CRITICAL,
            message_template="No active agents! System may be down."
        ),
    ]


# =============================================================================
# 5. Integrated Observability Stack
# =============================================================================

class ObservabilityStack:
    """
    Complete observability stack for agents.
    
    Combines:
    - Logging
    - Metrics
    - Tracing
    - Alerting
    """
    
    def __init__(self, service_name: str):
        self.service_name = service_name
        self.metrics = MetricsCollector()
        self.agent_metrics = AgentMetrics(self.metrics)
        self.tracer = Tracer(service_name)
        self.alert_manager = AlertManager()
        
        for rule in create_standard_alert_rules():
            self.alert_manager.add_rule(rule)
    
    def create_logger(self, agent_id: str) -> AgentLogger:
        """Create a logger for an agent."""
        return AgentLogger(agent_id)
    
    @contextmanager
    def observe_request(self, agent_id: str, user_id: str = None):
        """Context manager to observe a complete request."""
        start_time = time.time()
        
        class RequestContext:
            def __init__(self, stack, agent_id):
                self.stack = stack
                self.agent_id = agent_id
                self.input_tokens = 0
                self.output_tokens = 0
                self.error = None
            
            def set_tokens(self, input_tokens: int, output_tokens: int):
                self.input_tokens = input_tokens
                self.output_tokens = output_tokens
            
            def set_error(self, error: Exception):
                self.error = error
        
        ctx = RequestContext(self, agent_id)
        
        with self.tracer.start_span(f"agent_request_{agent_id}") as span:
            span.set_attribute("agent_id", agent_id)
            if user_id:
                span.set_attribute("user_id", user_id)
            
            try:
                yield ctx
                status = "success"
            except Exception as e:
                ctx.error = e
                status = "error"
                self.agent_metrics.record_error(agent_id, type(e).__name__)
                raise
            finally:
                latency_ms = (time.time() - start_time) * 1000
                
                self.agent_metrics.record_request(agent_id, status)
                self.agent_metrics.record_latency(agent_id, latency_ms)
                
                if ctx.input_tokens or ctx.output_tokens:
                    self.agent_metrics.record_tokens(
                        agent_id,
                        ctx.input_tokens,
                        ctx.output_tokens
                    )
    
    def get_dashboard_data(self) -> Dict[str, Any]:
        """Get data for monitoring dashboard."""
        metrics = self.metrics.get_all_metrics()
        
        return {
            "service": self.service_name,
            "timestamp": datetime.now().isoformat(),
            "metrics": metrics,
            "active_alerts": [
                {"name": a.name, "severity": a.severity.value, "message": a.message}
                for a in self.alert_manager.get_active_alerts()
            ],
            "recent_traces": {
                trace_id: [s.to_dict() for s in spans]
                for trace_id, spans in list(self.tracer.get_traces().items())[-10:]
            }
        }


# =============================================================================
# 6. Demo
# =============================================================================

def main():
    print("=" * 60)
    print("OBSERVABILITY & MONITORING")
    print("=" * 60)
    
    stack = ObservabilityStack("agent-service")
    logger = stack.create_logger("demo_agent")
    
    print("\n📌 STRUCTURED LOGGING:")
    print("-" * 40)
    logger.set_context(trace_id="abc123", user_id="user_456")
    logger.info("Agent started", model="gpt-4")
    logger.warning("High latency detected", latency_ms=5000)
    
    print("\n📌 METRICS COLLECTION:")
    print("-" * 40)
    stack.agent_metrics.record_request("agent_1", "success")
    stack.agent_metrics.record_latency("agent_1", 1500)
    stack.agent_metrics.record_tokens("agent_1", 100, 200)
    stack.agent_metrics.record_tool_call("agent_1", "search", True)
    
    print(json.dumps(stack.metrics.get_all_metrics(), indent=2))
    
    print("\n📌 DISTRIBUTED TRACING:")
    print("-" * 40)
    
    with stack.tracer.start_span("process_request") as parent:
        parent.set_attribute("query", "test query")
        
        with stack.tracer.start_span("llm_call") as child:
            child.set_attribute("model", "gpt-4")
            child.add_event("tokens_counted", {"input": 100, "output": 200})
            time.sleep(0.1)
        
        with stack.tracer.start_span("tool_execution") as child:
            child.set_attribute("tool", "search")
            time.sleep(0.05)
    
    for trace_id, spans in stack.tracer.get_traces().items():
        print(f"Trace {trace_id}:")
        for span in spans:
            print(f"  └─ {span.name}: {span.duration_ms:.1f}ms")
    
    print("\n📌 ALERTING:")
    print("-" * 40)
    
    def console_alert_handler(alert: Alert):
        print(f"🚨 [{alert.severity.value.upper()}] {alert.name}: {alert.message}")
    
    stack.alert_manager.add_handler(console_alert_handler)
    
    test_metrics = {"error_rate": 0.1, "p95_latency_ms": 15000}
    stack.alert_manager.check_rules(test_metrics)
    
    print("\n📊 Dashboard Data:")
    print(json.dumps(stack.get_dashboard_data(), indent=2, default=str)[:1000] + "...")


if __name__ == "__main__":
    main()
