"""
Module 5.2: Error Handling & Resilience
=======================================

Production-ready error handling patterns for agentic systems.
Includes retry strategies, circuit breakers, and fallback mechanisms.
"""

import os
import time
import random
from typing import Callable, Any, Optional, TypeVar
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import wraps
from enum import Enum
import logging

try:
    from tenacity import (
        retry,
        stop_after_attempt,
        wait_exponential,
        retry_if_exception_type,
        before_sleep_log
    )
    HAS_TENACITY = True
except ImportError:
    HAS_TENACITY = False
    # Minimal stub so module still loads
    def retry(*args, **kwargs):
        def decorator(fn): return fn
        return decorator
    def stop_after_attempt(n): return None
    def wait_exponential(**kwargs): return None
    def retry_if_exception_type(*args): return None
    def before_sleep_log(*args): return None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

T = TypeVar('T')


# =============================================================================
# 1. Custom Exceptions
# =============================================================================

class AgentError(Exception):
    """Base exception for agent errors."""
    pass


class LLMError(AgentError):
    """Errors related to LLM calls."""
    pass


class RateLimitError(LLMError):
    """Rate limit exceeded."""
    def __init__(self, retry_after: int = 60):
        self.retry_after = retry_after
        super().__init__(f"Rate limited. Retry after {retry_after}s")


class TokenLimitError(LLMError):
    """Token limit exceeded."""
    pass


class ToolExecutionError(AgentError):
    """Error executing a tool."""
    pass


class TimeoutError(AgentError):
    """Operation timed out."""
    pass


class AllProvidersFailedError(AgentError):
    """All fallback providers failed."""
    pass


# =============================================================================
# 2. Retry Decorators
# =============================================================================

def retry_with_exponential_backoff(
    max_attempts: int = 3,
    min_wait: float = 1,
    max_wait: float = 60,
    exceptions: tuple = (LLMError,)
):
    """
    Decorator for retrying with exponential backoff.
    
    Usage:
        @retry_with_exponential_backoff(max_attempts=3)
        def call_llm(prompt):
            return llm.generate(prompt)
    """
    return retry(
        stop=stop_after_attempt(max_attempts),
        wait=wait_exponential(multiplier=1, min=min_wait, max=max_wait),
        retry=retry_if_exception_type(exceptions),
        before_sleep=before_sleep_log(logger, logging.WARNING)
    )


def retry_with_jitter(
    max_attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0
):
    """
    Retry with exponential backoff and jitter to prevent thundering herd.
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            last_exception = None
            
            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    
                    if attempt < max_attempts - 1:
                        # Calculate delay with jitter
                        delay = min(base_delay * (2 ** attempt), max_delay)
                        jitter = random.uniform(0, delay * 0.1)
                        total_delay = delay + jitter
                        
                        logger.warning(
                            f"Attempt {attempt + 1} failed: {e}. "
                            f"Retrying in {total_delay:.2f}s"
                        )
                        time.sleep(total_delay)
            
            raise last_exception
        return wrapper
    return decorator


# =============================================================================
# 3. Circuit Breaker Pattern
# =============================================================================

class CircuitState(Enum):
    CLOSED = "closed"      # Normal operation
    OPEN = "open"          # Failing, reject requests
    HALF_OPEN = "half_open"  # Testing if recovered


@dataclass
class CircuitBreaker:
    """
    Circuit breaker to prevent cascading failures.
    
    States:
    - CLOSED: Normal operation, requests pass through
    - OPEN: Failing, requests are rejected immediately
    - HALF_OPEN: Testing recovery, limited requests allowed
    
    Usage:
        breaker = CircuitBreaker(failure_threshold=5)
        
        try:
            result = breaker.call(risky_function, arg1, arg2)
        except CircuitOpenError:
            # Handle circuit open
            pass
    """
    failure_threshold: int = 5
    recovery_timeout: int = 60  # seconds
    half_open_max_calls: int = 3
    
    state: CircuitState = field(default=CircuitState.CLOSED)
    failure_count: int = field(default=0)
    success_count: int = field(default=0)
    last_failure_time: Optional[datetime] = field(default=None)
    half_open_calls: int = field(default=0)
    
    def call(self, func: Callable[..., T], *args, **kwargs) -> T:
        """Execute function through circuit breaker."""
        self._check_state()
        
        if self.state == CircuitState.OPEN:
            raise CircuitOpenError(
                f"Circuit is open. Retry after {self._time_until_retry()}s"
            )
        
        try:
            result = func(*args, **kwargs)
            self._on_success()
            return result
        except Exception as e:
            self._on_failure()
            raise
    
    def _check_state(self):
        """Check and potentially transition state."""
        if self.state == CircuitState.OPEN:
            if self._should_try_recovery():
                self.state = CircuitState.HALF_OPEN
                self.half_open_calls = 0
                logger.info("Circuit transitioning to HALF_OPEN")
    
    def _should_try_recovery(self) -> bool:
        """Check if enough time has passed to try recovery."""
        if self.last_failure_time is None:
            return True
        
        elapsed = (datetime.now() - self.last_failure_time).total_seconds()
        return elapsed >= self.recovery_timeout
    
    def _time_until_retry(self) -> int:
        """Calculate seconds until retry is allowed."""
        if self.last_failure_time is None:
            return 0
        
        elapsed = (datetime.now() - self.last_failure_time).total_seconds()
        return max(0, int(self.recovery_timeout - elapsed))
    
    def _on_success(self):
        """Handle successful call."""
        if self.state == CircuitState.HALF_OPEN:
            self.half_open_calls += 1
            self.success_count += 1
            
            if self.success_count >= self.half_open_max_calls:
                self.state = CircuitState.CLOSED
                self.failure_count = 0
                self.success_count = 0
                logger.info("Circuit CLOSED after recovery")
        else:
            self.failure_count = 0
    
    def _on_failure(self):
        """Handle failed call."""
        self.failure_count += 1
        self.last_failure_time = datetime.now()
        
        if self.state == CircuitState.HALF_OPEN:
            self.state = CircuitState.OPEN
            logger.warning("Circuit OPEN after half-open failure")
        elif self.failure_count >= self.failure_threshold:
            self.state = CircuitState.OPEN
            logger.warning(f"Circuit OPEN after {self.failure_count} failures")
    
    def reset(self):
        """Manually reset the circuit breaker."""
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.success_count = 0
        self.last_failure_time = None


class CircuitOpenError(AgentError):
    """Raised when circuit breaker is open."""
    pass


# =============================================================================
# 4. Fallback Chain
# =============================================================================

@dataclass
class Provider:
    """Represents an LLM provider."""
    name: str
    client: Any
    model: str
    priority: int = 0
    enabled: bool = True


class FallbackChain:
    """
    Chain of providers with automatic fallback.
    
    Usage:
        chain = FallbackChain([
            Provider("openai", openai_client, "gpt-4"),
            Provider("anthropic", anthropic_client, "claude-3"),
            Provider("local", ollama_client, "llama3"),
        ])
        
        response = chain.generate(prompt)
    """
    
    def __init__(self, providers: list[Provider]):
        self.providers = sorted(providers, key=lambda p: p.priority)
        self.circuit_breakers = {
            p.name: CircuitBreaker(failure_threshold=3)
            for p in providers
        }
    
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate response with fallback."""
        errors = []
        
        for provider in self.providers:
            if not provider.enabled:
                continue
            
            breaker = self.circuit_breakers[provider.name]
            
            try:
                result = breaker.call(
                    self._call_provider,
                    provider,
                    prompt,
                    **kwargs
                )
                logger.info(f"Success with provider: {provider.name}")
                return result
                
            except CircuitOpenError:
                logger.warning(f"Circuit open for: {provider.name}")
                errors.append((provider.name, "circuit_open"))
                continue
                
            except Exception as e:
                logger.error(f"Provider {provider.name} failed: {e}")
                errors.append((provider.name, str(e)))
                continue
        
        raise AllProvidersFailedError(
            f"All providers failed: {errors}"
        )
    
    def _call_provider(self, provider: Provider, prompt: str, **kwargs) -> str:
        """Call a specific provider."""
        # This would be implemented based on provider type
        # Simplified for demonstration
        return f"Response from {provider.name}: {prompt[:50]}..."


# =============================================================================
# 5. Timeout Handler
# =============================================================================

import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout


def with_timeout(timeout_seconds: float):
    """
    Decorator to add timeout to a function.
    
    Usage:
        @with_timeout(30)
        def slow_operation():
            # ...
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(func, *args, **kwargs)
                try:
                    return future.result(timeout=timeout_seconds)
                except FuturesTimeout:
                    raise TimeoutError(
                        f"Operation timed out after {timeout_seconds}s"
                    )
        return wrapper
    return decorator


# =============================================================================
# 6. Graceful Degradation
# =============================================================================

@dataclass
class DegradedResponse:
    """Response when operating in degraded mode."""
    content: str
    is_degraded: bool
    degradation_reason: str
    original_error: Optional[str] = None


class GracefulDegrader:
    """
    Handles graceful degradation when primary systems fail.
    """
    
    def __init__(self):
        self.cache = {}
        self.default_responses = {}
    
    def register_default(self, operation: str, default: str):
        """Register a default response for an operation."""
        self.default_responses[operation] = default
    
    def cache_response(self, key: str, response: str):
        """Cache a response for potential fallback."""
        self.cache[key] = {
            "response": response,
            "timestamp": datetime.now()
        }
    
    def get_cached_or_default(
        self,
        operation: str,
        cache_key: Optional[str] = None,
        max_cache_age: int = 3600
    ) -> DegradedResponse:
        """Get cached response or default."""
        
        # Try cache first
        if cache_key and cache_key in self.cache:
            cached = self.cache[cache_key]
            age = (datetime.now() - cached["timestamp"]).total_seconds()
            
            if age < max_cache_age:
                return DegradedResponse(
                    content=cached["response"],
                    is_degraded=True,
                    degradation_reason="Using cached response"
                )
        
        # Fall back to default
        if operation in self.default_responses:
            return DegradedResponse(
                content=self.default_responses[operation],
                is_degraded=True,
                degradation_reason="Using default response"
            )
        
        return DegradedResponse(
            content="Service temporarily unavailable. Please try again later.",
            is_degraded=True,
            degradation_reason="No cached or default response available"
        )


# =============================================================================
# 7. Complete Resilient Agent Wrapper
# =============================================================================

class ResilientAgent:
    """
    Wrapper that adds resilience to any agent.
    """
    
    def __init__(
        self,
        agent,
        fallback_providers: list[Provider] = None,
        max_retries: int = 3,
        timeout: float = 60.0
    ):
        self.agent = agent
        self.fallback_chain = FallbackChain(fallback_providers) if fallback_providers else None
        self.max_retries = max_retries
        self.timeout = timeout
        self.circuit_breaker = CircuitBreaker()
        self.degrader = GracefulDegrader()
    
    @retry_with_exponential_backoff(max_attempts=3)
    def run(self, input_data: dict) -> dict:
        """Run the agent with full resilience."""
        try:
            # Try through circuit breaker
            return self.circuit_breaker.call(
                self._execute_with_timeout,
                input_data
            )
        except CircuitOpenError as e:
            logger.warning(f"Circuit open: {e}")
            return self._get_degraded_response(input_data, str(e))
        except Exception as e:
            logger.error(f"Agent execution failed: {e}")
            return self._get_degraded_response(input_data, str(e))
    
    def _execute_with_timeout(self, input_data: dict) -> dict:
        """Execute with timeout protection."""
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(self.agent.run, input_data)
            try:
                return future.result(timeout=self.timeout)
            except FuturesTimeout:
                raise TimeoutError(f"Agent timed out after {self.timeout}s")
    
    def _get_degraded_response(self, input_data: dict, error: str) -> dict:
        """Get degraded response when primary fails."""
        degraded = self.degrader.get_cached_or_default(
            operation="agent_run",
            cache_key=str(input_data.get("query", ""))
        )
        
        return {
            "response": degraded.content,
            "degraded": True,
            "reason": degraded.degradation_reason,
            "error": error
        }


# =============================================================================
# 8. Demonstration
# =============================================================================

def main():
    print("=" * 60)
    print("ERROR HANDLING & RESILIENCE PATTERNS")
    print("=" * 60)
    
    # Example 1: Circuit Breaker
    print("\n📌 Circuit Breaker Example:")
    print("-" * 40)
    
    breaker = CircuitBreaker(failure_threshold=3, recovery_timeout=10)
    
    def flaky_function(succeed: bool):
        if not succeed:
            raise LLMError("Simulated failure")
        return "Success!"
    
    # Simulate failures
    for i in range(5):
        try:
            result = breaker.call(flaky_function, i >= 4)  # Fail first 4
            print(f"  Call {i+1}: {result}")
        except CircuitOpenError as e:
            print(f"  Call {i+1}: Circuit OPEN - {e}")
        except LLMError as e:
            print(f"  Call {i+1}: Failed - {e}")
    
    print(f"  Final state: {breaker.state.value}")
    
    # Example 2: Retry with backoff
    print("\n📌 Retry with Backoff Example:")
    print("-" * 40)
    print("""
    @retry_with_exponential_backoff(max_attempts=3)
    def call_llm(prompt):
        # Will retry up to 3 times with exponential backoff
        return llm.generate(prompt)
    """)
    
    # Example 3: Fallback chain
    print("\n📌 Fallback Chain Example:")
    print("-" * 40)
    print("""
    chain = FallbackChain([
        Provider("primary", client1, "gpt-4", priority=0),
        Provider("secondary", client2, "claude-3", priority=1),
        Provider("tertiary", client3, "llama3", priority=2),
    ])
    
    # Automatically falls back if primary fails
    response = chain.generate(prompt)
    """)
    
    # Summary
    print("\n" + "=" * 60)
    print("KEY RESILIENCE PATTERNS:")
    print("=" * 60)
    print("""
    1. RETRY WITH BACKOFF
       - Automatically retry transient failures
       - Exponential backoff prevents overwhelming services
       - Jitter prevents thundering herd
    
    2. CIRCUIT BREAKER
       - Fail fast when service is down
       - Prevent cascade failures
       - Auto-recovery after timeout
    
    3. FALLBACK CHAIN
       - Multiple providers for redundancy
       - Automatic failover
       - Per-provider circuit breakers
    
    4. GRACEFUL DEGRADATION
       - Cached responses as fallback
       - Default responses for common queries
       - Clear indication of degraded state
    
    5. TIMEOUT HANDLING
       - Prevent hanging requests
       - Free up resources
       - Enable fallback quickly
    """)


if __name__ == "__main__":
    main()
