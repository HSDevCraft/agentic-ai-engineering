"""
Capstone Project: Unified LLM Client
====================================

Production-ready LLM client with:
- Multi-provider support (OpenAI, Anthropic, Google)
- Automatic fallback
- Rate limiting
- Caching
- Cost tracking
"""

import os
import time
import hashlib
from typing import Dict, List, Any, Optional, Union, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from abc import ABC, abstractmethod
import json
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# =============================================================================
# 1. Data Structures
# =============================================================================

class Provider(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"
    LOCAL = "local"


class MessageRole(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass
class Message:
    """A chat message."""
    role: MessageRole
    content: str
    name: Optional[str] = None
    tool_calls: Optional[List[Dict]] = None
    tool_call_id: Optional[str] = None
    
    def to_openai_format(self) -> dict:
        msg = {"role": self.role.value, "content": self.content}
        if self.name:
            msg["name"] = self.name
        if self.tool_calls:
            msg["tool_calls"] = self.tool_calls
        if self.tool_call_id:
            msg["tool_call_id"] = self.tool_call_id
        return msg
    
    def to_anthropic_format(self) -> dict:
        if self.role == MessageRole.SYSTEM:
            return None  # Handled separately in Anthropic
        return {"role": self.role.value, "content": self.content}


@dataclass
class LLMResponse:
    """Response from LLM."""
    content: str
    model: str
    provider: Provider
    input_tokens: int
    output_tokens: int
    total_tokens: int
    latency_ms: float
    cost: float
    tool_calls: Optional[List[Dict]] = None
    finish_reason: str = "stop"
    cached: bool = False


@dataclass
class ModelConfig:
    """Configuration for a model."""
    provider: Provider
    model_id: str
    max_tokens: int = 4096
    temperature: float = 0.7
    cost_per_1k_input: float = 0.0
    cost_per_1k_output: float = 0.0
    rate_limit_rpm: int = 60
    context_window: int = 128000


# =============================================================================
# 2. Cost Calculator
# =============================================================================

# Pricing as of 2024 (update as needed)
MODEL_PRICING = {
    "gpt-4-turbo-preview": {"input": 0.01, "output": 0.03},
    "gpt-4o": {"input": 0.005, "output": 0.015},
    "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
    "gpt-3.5-turbo": {"input": 0.0005, "output": 0.0015},
    "claude-3-opus": {"input": 0.015, "output": 0.075},
    "claude-3-sonnet": {"input": 0.003, "output": 0.015},
    "claude-3-haiku": {"input": 0.00025, "output": 0.00125},
    "gemini-pro": {"input": 0.00025, "output": 0.0005},
}


def calculate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Calculate cost for a request."""
    pricing = MODEL_PRICING.get(model, {"input": 0.001, "output": 0.002})
    input_cost = (input_tokens / 1000) * pricing["input"]
    output_cost = (output_tokens / 1000) * pricing["output"]
    return input_cost + output_cost


# =============================================================================
# 3. Response Cache
# =============================================================================

class ResponseCache:
    """Simple in-memory cache for LLM responses."""
    
    def __init__(self, max_size: int = 1000, ttl_seconds: int = 3600):
        self.max_size = max_size
        self.ttl = timedelta(seconds=ttl_seconds)
        self._cache: Dict[str, tuple[LLMResponse, datetime]] = {}
    
    def _generate_key(self, messages: List[Message], model: str, **kwargs) -> str:
        """Generate cache key from request."""
        content = json.dumps({
            "messages": [m.to_openai_format() for m in messages],
            "model": model,
            **kwargs
        }, sort_keys=True)
        return hashlib.md5(content.encode()).hexdigest()
    
    def get(self, messages: List[Message], model: str, **kwargs) -> Optional[LLMResponse]:
        """Get cached response if exists and not expired."""
        key = self._generate_key(messages, model, **kwargs)
        
        if key in self._cache:
            response, timestamp = self._cache[key]
            if datetime.now() - timestamp < self.ttl:
                response.cached = True
                return response
            else:
                del self._cache[key]
        
        return None
    
    def set(self, messages: List[Message], model: str, response: LLMResponse, **kwargs):
        """Cache a response."""
        if len(self._cache) >= self.max_size:
            # Remove oldest entry
            oldest_key = min(self._cache, key=lambda k: self._cache[k][1])
            del self._cache[oldest_key]
        
        key = self._generate_key(messages, model, **kwargs)
        self._cache[key] = (response, datetime.now())
    
    def clear(self):
        """Clear the cache."""
        self._cache.clear()


# =============================================================================
# 4. Rate Limiter
# =============================================================================

class RateLimiter:
    """Token bucket rate limiter."""
    
    def __init__(self, requests_per_minute: int = 60):
        self.rpm = requests_per_minute
        self.tokens = requests_per_minute
        self.last_update = time.time()
        self._lock_time = 1.0 / (requests_per_minute / 60)  # Min time between requests
    
    def acquire(self) -> float:
        """
        Acquire a token, waiting if necessary.
        Returns the wait time in seconds.
        """
        now = time.time()
        elapsed = now - self.last_update
        
        # Refill tokens
        self.tokens = min(self.rpm, self.tokens + elapsed * (self.rpm / 60))
        self.last_update = now
        
        if self.tokens >= 1:
            self.tokens -= 1
            return 0.0
        else:
            # Calculate wait time
            wait_time = (1 - self.tokens) * (60 / self.rpm)
            time.sleep(wait_time)
            self.tokens = 0
            self.last_update = time.time()
            return wait_time


# =============================================================================
# 5. Provider Clients
# =============================================================================

class BaseProviderClient(ABC):
    """Abstract base class for provider clients."""
    
    @abstractmethod
    def chat(
        self,
        messages: List[Message],
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        tools: Optional[List[Dict]] = None,
        **kwargs
    ) -> LLMResponse:
        pass


class OpenAIClient(BaseProviderClient):
    """OpenAI API client."""
    
    def __init__(self):
        from openai import OpenAI
        self.client = OpenAI()
    
    def chat(
        self,
        messages: List[Message],
        model: str = "gpt-4-turbo-preview",
        temperature: float = 0.7,
        max_tokens: int = 4096,
        tools: Optional[List[Dict]] = None,
        **kwargs
    ) -> LLMResponse:
        start_time = time.time()
        
        request_params = {
            "model": model,
            "messages": [m.to_openai_format() for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        
        if tools:
            request_params["tools"] = tools
        
        response = self.client.chat.completions.create(**request_params)
        
        latency = (time.time() - start_time) * 1000
        
        tool_calls = None
        if response.choices[0].message.tool_calls:
            tool_calls = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments
                    }
                }
                for tc in response.choices[0].message.tool_calls
            ]
        
        return LLMResponse(
            content=response.choices[0].message.content or "",
            model=model,
            provider=Provider.OPENAI,
            input_tokens=response.usage.prompt_tokens,
            output_tokens=response.usage.completion_tokens,
            total_tokens=response.usage.total_tokens,
            latency_ms=latency,
            cost=calculate_cost(model, response.usage.prompt_tokens, response.usage.completion_tokens),
            tool_calls=tool_calls,
            finish_reason=response.choices[0].finish_reason
        )


class AnthropicClient(BaseProviderClient):
    """Anthropic API client."""
    
    def __init__(self):
        from anthropic import Anthropic
        self.client = Anthropic()
    
    def chat(
        self,
        messages: List[Message],
        model: str = "claude-3-sonnet-20240229",
        temperature: float = 0.7,
        max_tokens: int = 4096,
        tools: Optional[List[Dict]] = None,
        **kwargs
    ) -> LLMResponse:
        start_time = time.time()
        
        # Extract system message
        system = ""
        chat_messages = []
        for m in messages:
            if m.role == MessageRole.SYSTEM:
                system = m.content
            else:
                formatted = m.to_anthropic_format()
                if formatted:
                    chat_messages.append(formatted)
        
        response = self.client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=chat_messages,
        )
        
        latency = (time.time() - start_time) * 1000
        
        return LLMResponse(
            content=response.content[0].text,
            model=model,
            provider=Provider.ANTHROPIC,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            total_tokens=response.usage.input_tokens + response.usage.output_tokens,
            latency_ms=latency,
            cost=calculate_cost(model, response.usage.input_tokens, response.usage.output_tokens),
            finish_reason=response.stop_reason
        )


# =============================================================================
# 6. Unified LLM Client
# =============================================================================

class LLMClient:
    """
    Unified LLM client with multi-provider support.
    
    Features:
    - Automatic provider selection and fallback
    - Response caching
    - Rate limiting
    - Cost tracking
    - Usage metrics
    """
    
    def __init__(
        self,
        primary_provider: Provider = Provider.OPENAI,
        fallback_providers: List[Provider] = None,
        enable_cache: bool = True,
        enable_rate_limiting: bool = True
    ):
        self.primary_provider = primary_provider
        self.fallback_providers = fallback_providers or []
        
        # Initialize clients
        self._clients: Dict[Provider, BaseProviderClient] = {}
        self._init_clients()
        
        # Initialize cache
        self.cache = ResponseCache() if enable_cache else None
        
        # Initialize rate limiters per provider
        self._rate_limiters: Dict[Provider, RateLimiter] = {}
        if enable_rate_limiting:
            for provider in [primary_provider] + self.fallback_providers:
                self._rate_limiters[provider] = RateLimiter(60)
        
        # Usage tracking
        self._usage = {
            "total_requests": 0,
            "total_tokens": 0,
            "total_cost": 0.0,
            "cache_hits": 0,
            "by_provider": {}
        }
    
    def _init_clients(self):
        """Initialize provider clients."""
        all_providers = [self.primary_provider] + self.fallback_providers
        
        for provider in all_providers:
            try:
                if provider == Provider.OPENAI:
                    self._clients[provider] = OpenAIClient()
                elif provider == Provider.ANTHROPIC:
                    self._clients[provider] = AnthropicClient()
                # Add more providers as needed
            except Exception as e:
                print(f"Failed to initialize {provider}: {e}")
    
    def chat(
        self,
        messages: List[Message],
        model: str = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        tools: Optional[List[Dict]] = None,
        use_cache: bool = True,
        **kwargs
    ) -> LLMResponse:
        """
        Send a chat request.
        
        Args:
            messages: List of messages
            model: Model to use (or None for default)
            temperature: Sampling temperature
            max_tokens: Max tokens in response
            tools: Tool definitions for function calling
            use_cache: Whether to use cache
            
        Returns:
            LLM response
        """
        # Check cache
        if self.cache and use_cache:
            cached = self.cache.get(messages, model or "default", temperature=temperature)
            if cached:
                self._usage["cache_hits"] += 1
                return cached
        
        # Determine model based on provider
        if model is None:
            model = self._get_default_model(self.primary_provider)
        
        # Try providers in order
        providers = [self.primary_provider] + self.fallback_providers
        last_error = None
        
        for provider in providers:
            if provider not in self._clients:
                continue
            
            try:
                # Apply rate limiting
                if provider in self._rate_limiters:
                    self._rate_limiters[provider].acquire()
                
                # Make request
                response = self._clients[provider].chat(
                    messages=messages,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    tools=tools,
                    **kwargs
                )
                
                # Update usage
                self._update_usage(response)
                
                # Cache response
                if self.cache and use_cache:
                    self.cache.set(messages, model, response, temperature=temperature)
                
                return response
                
            except Exception as e:
                last_error = e
                print(f"Provider {provider} failed: {e}")
                continue
        
        raise RuntimeError(f"All providers failed. Last error: {last_error}")
    
    def _get_default_model(self, provider: Provider) -> str:
        """Get default model for a provider."""
        defaults = {
            Provider.OPENAI: "gpt-4-turbo-preview",
            Provider.ANTHROPIC: "claude-3-sonnet-20240229",
            Provider.GOOGLE: "gemini-pro",
        }
        return defaults.get(provider, "gpt-4-turbo-preview")
    
    def _update_usage(self, response: LLMResponse):
        """Update usage statistics."""
        self._usage["total_requests"] += 1
        self._usage["total_tokens"] += response.total_tokens
        self._usage["total_cost"] += response.cost
        
        provider = response.provider.value
        if provider not in self._usage["by_provider"]:
            self._usage["by_provider"][provider] = {
                "requests": 0,
                "tokens": 0,
                "cost": 0.0
            }
        
        self._usage["by_provider"][provider]["requests"] += 1
        self._usage["by_provider"][provider]["tokens"] += response.total_tokens
        self._usage["by_provider"][provider]["cost"] += response.cost
    
    def get_usage(self) -> Dict[str, Any]:
        """Get usage statistics."""
        return self._usage.copy()
    
    def reset_usage(self):
        """Reset usage statistics."""
        self._usage = {
            "total_requests": 0,
            "total_tokens": 0,
            "total_cost": 0.0,
            "cache_hits": 0,
            "by_provider": {}
        }


# =============================================================================
# 7. Helper Functions
# =============================================================================

def create_message(role: str, content: str, **kwargs) -> Message:
    """Create a message with the given role and content."""
    return Message(role=MessageRole(role), content=content, **kwargs)


def create_client(
    provider: str = "openai",
    fallbacks: List[str] = None
) -> LLMClient:
    """Create an LLM client with the specified provider."""
    primary = Provider(provider)
    fallback_providers = [Provider(f) for f in (fallbacks or [])]
    return LLMClient(primary_provider=primary, fallback_providers=fallback_providers)


# =============================================================================
# 8. Demo
# =============================================================================

def main():
    print("=" * 60)
    print("CAPSTONE: UNIFIED LLM CLIENT")
    print("=" * 60)
    
    print("""
📌 LLM Client Features:

1. MULTI-PROVIDER SUPPORT
   - OpenAI (GPT-4, GPT-3.5)
   - Anthropic (Claude 3)
   - Google (Gemini)
   - Local models (Ollama)

2. AUTOMATIC FALLBACK
   - Primary provider fails → Try fallback
   - Configurable provider chain
   - Graceful degradation

3. RESPONSE CACHING
   - In-memory cache
   - Configurable TTL
   - Cache key from request hash

4. RATE LIMITING
   - Token bucket algorithm
   - Per-provider limits
   - Automatic request spacing

5. COST TRACKING
   - Per-request cost calculation
   - Usage statistics
   - Provider breakdown

Usage:
    # Create client
    client = LLMClient(
        primary_provider=Provider.OPENAI,
        fallback_providers=[Provider.ANTHROPIC]
    )
    
    # Send request
    messages = [
        Message(role=MessageRole.SYSTEM, content="You are helpful."),
        Message(role=MessageRole.USER, content="Hello!")
    ]
    
    response = client.chat(messages)
    print(response.content)
    print(f"Cost: ${response.cost:.4f}")
    
    # Get usage stats
    usage = client.get_usage()
    print(f"Total cost: ${usage['total_cost']:.4f}")
    """)


if __name__ == "__main__":
    main()
