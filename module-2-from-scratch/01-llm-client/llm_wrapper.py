"""
Module 2.1: LLM Client Wrapper
==============================

A unified abstraction layer for multiple LLM providers.
This allows your agent to work with different models without code changes.
"""

import os
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Generator, Optional
from enum import Enum
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# =============================================================================
# 1. Data Structures
# =============================================================================

class MessageRole(Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass
class Message:
    """Unified message format across providers."""
    role: MessageRole
    content: str
    name: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_calls: Optional[list[dict]] = None
    
    def to_openai_format(self) -> dict:
        msg = {"role": self.role.value, "content": self.content}
        if self.name:
            msg["name"] = self.name
        if self.tool_call_id:
            msg["tool_call_id"] = self.tool_call_id
        if self.tool_calls:
            msg["tool_calls"] = self.tool_calls
        return msg
    
    def to_anthropic_format(self) -> dict:
        return {"role": self.role.value, "content": self.content}


@dataclass
class LLMResponse:
    """Unified response format across providers."""
    content: str
    model: str
    tool_calls: Optional[list[dict]] = None
    usage: dict = field(default_factory=dict)
    finish_reason: str = "stop"
    raw_response: Any = None


@dataclass
class LLMConfig:
    """Configuration for LLM requests."""
    model: str
    temperature: float = 0.7
    max_tokens: int = 1000
    top_p: float = 1.0
    stop: Optional[list[str]] = None
    tools: Optional[list[dict]] = None
    tool_choice: str = "auto"


# =============================================================================
# 2. Base LLM Client Interface
# =============================================================================

class BaseLLMClient(ABC):
    """Abstract base class for LLM providers."""
    
    @abstractmethod
    def chat(
        self, 
        messages: list[Message], 
        config: LLMConfig
    ) -> LLMResponse:
        """Send a chat completion request."""
        pass
    
    @abstractmethod
    def stream(
        self, 
        messages: list[Message], 
        config: LLMConfig
    ) -> Generator[str, None, None]:
        """Stream a chat completion response."""
        pass
    
    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        pass


# =============================================================================
# 3. OpenAI Client Implementation
# =============================================================================

class OpenAIClient(BaseLLMClient):
    """OpenAI API client implementation."""
    
    def __init__(self, api_key: Optional[str] = None):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
    
    def chat(self, messages: list[Message], config: LLMConfig) -> LLMResponse:
        """Send a chat completion request to OpenAI."""
        
        # Convert messages to OpenAI format
        openai_messages = [m.to_openai_format() for m in messages]
        
        # Build request kwargs
        kwargs = {
            "model": config.model,
            "messages": openai_messages,
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
            "top_p": config.top_p,
        }
        
        if config.stop:
            kwargs["stop"] = config.stop
        
        if config.tools:
            kwargs["tools"] = config.tools
            kwargs["tool_choice"] = config.tool_choice
        
        # Make request
        response = self.client.chat.completions.create(**kwargs)
        
        # Parse response
        choice = response.choices[0]
        
        tool_calls = None
        if choice.message.tool_calls:
            tool_calls = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments
                    }
                }
                for tc in choice.message.tool_calls
            ]
        
        return LLMResponse(
            content=choice.message.content or "",
            model=response.model,
            tool_calls=tool_calls,
            usage={
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
            },
            finish_reason=choice.finish_reason,
            raw_response=response
        )
    
    def stream(self, messages: list[Message], config: LLMConfig) -> Generator[str, None, None]:
        """Stream a chat completion response."""
        openai_messages = [m.to_openai_format() for m in messages]
        
        stream = self.client.chat.completions.create(
            model=config.model,
            messages=openai_messages,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            stream=True
        )
        
        for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
    
    def count_tokens(self, text: str) -> int:
        """Count tokens using tiktoken."""
        try:
            import tiktoken
            encoding = tiktoken.encoding_for_model("gpt-4")
            return len(encoding.encode(text))
        except Exception:
            # Fallback: rough estimate
            return len(text) // 4


# =============================================================================
# 4. Anthropic Client Implementation
# =============================================================================

class AnthropicClient(BaseLLMClient):
    """Anthropic Claude API client implementation."""
    
    def __init__(self, api_key: Optional[str] = None):
        from anthropic import Anthropic
        self.client = Anthropic(api_key=api_key or os.getenv("ANTHROPIC_API_KEY"))
    
    def chat(self, messages: list[Message], config: LLMConfig) -> LLMResponse:
        """Send a chat completion request to Anthropic."""
        
        # Extract system message
        system_content = ""
        chat_messages = []
        
        for msg in messages:
            if msg.role == MessageRole.SYSTEM:
                system_content += msg.content + "\n"
            else:
                chat_messages.append({
                    "role": msg.role.value,
                    "content": msg.content
                })
        
        # Build request
        kwargs = {
            "model": config.model,
            "max_tokens": config.max_tokens,
            "messages": chat_messages,
        }
        
        if system_content:
            kwargs["system"] = system_content.strip()
        
        if config.tools:
            # Convert OpenAI tool format to Anthropic
            anthropic_tools = []
            for tool in config.tools:
                if tool["type"] == "function":
                    anthropic_tools.append({
                        "name": tool["function"]["name"],
                        "description": tool["function"]["description"],
                        "input_schema": tool["function"]["parameters"]
                    })
            kwargs["tools"] = anthropic_tools
        
        # Make request
        response = self.client.messages.create(**kwargs)
        
        # Parse response
        content = ""
        tool_calls = []
        
        for block in response.content:
            if block.type == "text":
                content += block.text
            elif block.type == "tool_use":
                tool_calls.append({
                    "id": block.id,
                    "type": "function",
                    "function": {
                        "name": block.name,
                        "arguments": json.dumps(block.input)
                    }
                })
        
        return LLMResponse(
            content=content,
            model=response.model,
            tool_calls=tool_calls if tool_calls else None,
            usage={
                "prompt_tokens": response.usage.input_tokens,
                "completion_tokens": response.usage.output_tokens,
                "total_tokens": response.usage.input_tokens + response.usage.output_tokens
            },
            finish_reason=response.stop_reason,
            raw_response=response
        )
    
    def stream(self, messages: list[Message], config: LLMConfig) -> Generator[str, None, None]:
        """Stream a chat completion response."""
        system_content = ""
        chat_messages = []
        
        for msg in messages:
            if msg.role == MessageRole.SYSTEM:
                system_content += msg.content + "\n"
            else:
                chat_messages.append({
                    "role": msg.role.value,
                    "content": msg.content
                })
        
        kwargs = {
            "model": config.model,
            "max_tokens": config.max_tokens,
            "messages": chat_messages,
        }
        
        if system_content:
            kwargs["system"] = system_content.strip()
        
        with self.client.messages.stream(**kwargs) as stream:
            for text in stream.text_stream:
                yield text
    
    def count_tokens(self, text: str) -> int:
        """Rough token estimate for Anthropic."""
        return len(text) // 4


# =============================================================================
# 5. Unified LLM Client (Factory Pattern)
# =============================================================================

class LLMClient:
    """
    Unified LLM client that routes to the appropriate provider.
    
    Usage:
        client = LLMClient()
        response = client.chat(messages, config)
    """
    
    PROVIDERS = {
        # OpenAI models
        "gpt-4": "openai",
        "gpt-4-turbo": "openai",
        "gpt-4-turbo-preview": "openai",
        "gpt-4o": "openai",
        "gpt-4o-mini": "openai",
        "gpt-3.5-turbo": "openai",
        
        # Anthropic models
        "claude-3-opus": "anthropic",
        "claude-3-sonnet": "anthropic",
        "claude-3-haiku": "anthropic",
        "claude-3-5-sonnet": "anthropic",
    }
    
    def __init__(self):
        self._clients: dict[str, BaseLLMClient] = {}
    
    def _get_client(self, model: str) -> BaseLLMClient:
        """Get or create the appropriate client for a model."""
        # Determine provider
        provider = None
        for model_prefix, prov in self.PROVIDERS.items():
            if model.startswith(model_prefix):
                provider = prov
                break
        
        if not provider:
            # Default to OpenAI for unknown models
            provider = "openai"
        
        # Create client if needed
        if provider not in self._clients:
            if provider == "openai":
                self._clients[provider] = OpenAIClient()
            elif provider == "anthropic":
                self._clients[provider] = AnthropicClient()
            else:
                raise ValueError(f"Unknown provider: {provider}")
        
        return self._clients[provider]
    
    def chat(self, messages: list[Message], config: LLMConfig) -> LLMResponse:
        """Send a chat completion request."""
        client = self._get_client(config.model)
        return client.chat(messages, config)
    
    def stream(self, messages: list[Message], config: LLMConfig) -> Generator[str, None, None]:
        """Stream a chat completion response."""
        client = self._get_client(config.model)
        return client.stream(messages, config)
    
    def count_tokens(self, text: str, model: str = "gpt-4") -> int:
        """Count tokens for a given model."""
        client = self._get_client(model)
        return client.count_tokens(text)


# =============================================================================
# 6. Helper Functions
# =============================================================================

def create_message(role: str, content: str, **kwargs) -> Message:
    """Helper to create a Message object."""
    return Message(role=MessageRole(role), content=content, **kwargs)


def create_config(
    model: str = "gpt-4-turbo-preview",
    temperature: float = 0.7,
    max_tokens: int = 1000,
    tools: Optional[list[dict]] = None
) -> LLMConfig:
    """Helper to create an LLMConfig object."""
    return LLMConfig(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        tools=tools
    )


# =============================================================================
# 7. Usage Examples
# =============================================================================

def example_basic_chat():
    """Basic chat example."""
    client = LLMClient()
    
    messages = [
        create_message("system", "You are a helpful assistant."),
        create_message("user", "What is the capital of France?")
    ]
    
    config = create_config(model="gpt-4-turbo-preview", temperature=0.3)
    response = client.chat(messages, config)
    
    print(f"Response: {response.content}")
    print(f"Tokens used: {response.usage}")


def example_streaming():
    """Streaming response example."""
    client = LLMClient()
    
    messages = [
        create_message("user", "Write a haiku about programming.")
    ]
    
    config = create_config(model="gpt-4-turbo-preview")
    
    print("Streaming response: ", end="", flush=True)
    for chunk in client.stream(messages, config):
        print(chunk, end="", flush=True)
    print()


def example_tool_calling():
    """Tool calling example."""
    client = LLMClient()
    
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string", "description": "City name"}
                    },
                    "required": ["location"]
                }
            }
        }
    ]
    
    messages = [
        create_message("user", "What's the weather in Tokyo?")
    ]
    
    config = create_config(model="gpt-4-turbo-preview", tools=tools)
    response = client.chat(messages, config)
    
    if response.tool_calls:
        print(f"Tool calls: {response.tool_calls}")
    else:
        print(f"Response: {response.content}")


if __name__ == "__main__":
    print("=" * 60)
    print("LLM CLIENT WRAPPER - EXAMPLES")
    print("=" * 60)
    
    # Uncomment to run examples (requires API keys)
    # example_basic_chat()
    # example_streaming()
    # example_tool_calling()
    
    print("\n[Uncomment example functions and add API keys to run]")
