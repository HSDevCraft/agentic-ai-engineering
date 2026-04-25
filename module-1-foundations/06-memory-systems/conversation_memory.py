"""
Module 1.6: Memory Systems - Conversation Memory
================================================

This file demonstrates different approaches to managing conversation memory
in agentic systems - a critical component for maintaining context.
"""

import os
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

try:
    from openai import OpenAI
    from dotenv import load_dotenv
    load_dotenv()
    _client = OpenAI(api_key=os.getenv("OPENAI_API_KEY")) if os.getenv("OPENAI_API_KEY") else None
except ImportError:
    _client = None

client = _client  # backward compat


# =============================================================================
# 1. Message Data Structure
# =============================================================================

@dataclass
class Message:
    """Represents a single message in a conversation."""
    role: str  # "user", "assistant", "system", "tool"
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: dict = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        """Convert to OpenAI message format."""
        return {"role": self.role, "content": self.content}
    
    def token_estimate(self) -> int:
        """Rough estimate of tokens (4 chars ≈ 1 token)."""
        return len(self.content) // 4


# =============================================================================
# 2. Base Memory Interface
# =============================================================================

class BaseMemory(ABC):
    """Abstract base class for memory implementations."""
    
    @abstractmethod
    def add_message(self, message: Message) -> None:
        """Add a message to memory."""
        pass
    
    @abstractmethod
    def get_messages(self) -> list[dict]:
        """Get messages in OpenAI format."""
        pass
    
    @abstractmethod
    def clear(self) -> None:
        """Clear all messages."""
        pass
    
    @abstractmethod
    def get_token_count(self) -> int:
        """Get estimated token count."""
        pass


# =============================================================================
# 3. Buffer Memory (Simple - Keep All Messages)
# =============================================================================

class BufferMemory(BaseMemory):
    """
    Simple buffer that keeps all messages.
    
    Pros: Simple, complete history
    Cons: Can exceed token limits with long conversations
    """
    
    def __init__(self):
        self.messages: list[Message] = []
    
    def add_message(self, message: Message) -> None:
        self.messages.append(message)
    
    def get_messages(self) -> list[dict]:
        return [m.to_dict() for m in self.messages]
    
    def clear(self) -> None:
        self.messages = []
    
    def get_token_count(self) -> int:
        return sum(m.token_estimate() for m in self.messages)


# =============================================================================
# 4. Sliding Window Memory (Keep Last N Messages)
# =============================================================================

class SlidingWindowMemory(BaseMemory):
    """
    Keeps only the last N messages.
    
    Pros: Bounded memory usage
    Cons: Loses older context
    """
    
    def __init__(self, window_size: int = 10):
        self.window_size = window_size
        self.messages: list[Message] = []
    
    def add_message(self, message: Message) -> None:
        self.messages.append(message)
        # Keep only last N messages
        if len(self.messages) > self.window_size:
            self.messages = self.messages[-self.window_size:]
    
    def get_messages(self) -> list[dict]:
        return [m.to_dict() for m in self.messages]
    
    def clear(self) -> None:
        self.messages = []
    
    def get_token_count(self) -> int:
        return sum(m.token_estimate() for m in self.messages)


# =============================================================================
# 5. Token-Limited Memory (Keep Messages Within Token Budget)
# =============================================================================

class TokenLimitedMemory(BaseMemory):
    """
    Keeps messages within a token budget, removing oldest first.
    
    Pros: Respects token limits while maximizing context
    Cons: Older messages lost
    """
    
    def __init__(self, max_tokens: int = 4000):
        self.max_tokens = max_tokens
        self.messages: list[Message] = []
    
    def add_message(self, message: Message) -> None:
        self.messages.append(message)
        self._trim_to_budget()
    
    def _trim_to_budget(self) -> None:
        """Remove oldest messages until within budget."""
        while self.get_token_count() > self.max_tokens and len(self.messages) > 1:
            self.messages.pop(0)
    
    def get_messages(self) -> list[dict]:
        return [m.to_dict() for m in self.messages]
    
    def clear(self) -> None:
        self.messages = []
    
    def get_token_count(self) -> int:
        return sum(m.token_estimate() for m in self.messages)


# =============================================================================
# 6. Summary Memory (Summarize Old Messages)
# =============================================================================

class SummaryMemory(BaseMemory):
    """
    Summarizes older messages to preserve context while saving tokens.
    
    Pros: Preserves important context from older messages
    Cons: Loses detail, requires additional LLM calls
    """
    
    def __init__(
        self, 
        max_recent_messages: int = 6,
        summarize_threshold: int = 10,
        model: str = "gpt-3.5-turbo"
    ):
        self.max_recent_messages = max_recent_messages
        self.summarize_threshold = summarize_threshold
        self.model = model
        self.messages: list[Message] = []
        self.summary: Optional[str] = None
    
    def add_message(self, message: Message) -> None:
        self.messages.append(message)
        
        # Check if we need to summarize
        if len(self.messages) > self.summarize_threshold:
            self._create_summary()
    
    def _create_summary(self) -> None:
        """Summarize older messages."""
        # Messages to summarize (keep recent ones)
        to_summarize = self.messages[:-self.max_recent_messages]
        
        if not to_summarize:
            return
        
        # Create summary using LLM
        conversation_text = "\n".join(
            f"{m.role}: {m.content}" for m in to_summarize
        )
        
        summary_prompt = f"""Summarize the following conversation, preserving key information, 
decisions made, and important context. Be concise but comprehensive.

Conversation:
{conversation_text}

Summary:"""
        
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": summary_prompt}],
                max_tokens=500,
                temperature=0.3
            )
            
            new_summary = response.choices[0].message.content
            
            # Combine with existing summary if present
            if self.summary:
                self.summary = f"{self.summary}\n\nMore recent context:\n{new_summary}"
            else:
                self.summary = new_summary
            
            # Keep only recent messages
            self.messages = self.messages[-self.max_recent_messages:]
            
        except Exception as e:
            print(f"Summary creation failed: {e}")
    
    def get_messages(self) -> list[dict]:
        """Get messages with summary as context."""
        messages = []
        
        if self.summary:
            messages.append({
                "role": "system",
                "content": f"Previous conversation summary:\n{self.summary}"
            })
        
        messages.extend([m.to_dict() for m in self.messages])
        return messages
    
    def clear(self) -> None:
        self.messages = []
        self.summary = None
    
    def get_token_count(self) -> int:
        summary_tokens = len(self.summary) // 4 if self.summary else 0
        message_tokens = sum(m.token_estimate() for m in self.messages)
        return summary_tokens + message_tokens


# =============================================================================
# 7. Hybrid Memory (Combines Multiple Strategies)
# =============================================================================

class HybridMemory(BaseMemory):
    """
    Combines summary for old messages with full context for recent ones.
    Includes important message preservation.
    
    Pros: Balances context preservation with token efficiency
    Cons: More complex, requires tuning
    """
    
    def __init__(
        self,
        max_tokens: int = 4000,
        recent_window: int = 6,
        important_keywords: list[str] = None
    ):
        self.max_tokens = max_tokens
        self.recent_window = recent_window
        self.important_keywords = important_keywords or ["important", "remember", "key", "critical"]
        
        self.messages: list[Message] = []
        self.important_messages: list[Message] = []
        self.summary: Optional[str] = None
    
    def add_message(self, message: Message) -> None:
        self.messages.append(message)
        
        # Check if message is important
        if self._is_important(message):
            self.important_messages.append(message)
        
        # Manage memory
        self._manage_memory()
    
    def _is_important(self, message: Message) -> bool:
        """Check if a message should be preserved."""
        content_lower = message.content.lower()
        return any(kw in content_lower for kw in self.important_keywords)
    
    def _manage_memory(self) -> None:
        """Ensure memory stays within bounds."""
        if self.get_token_count() > self.max_tokens:
            self._summarize_old_messages()
    
    def _summarize_old_messages(self) -> None:
        """Summarize messages beyond the recent window."""
        if len(self.messages) <= self.recent_window:
            return
        
        to_summarize = self.messages[:-self.recent_window]
        
        conversation_text = "\n".join(
            f"{m.role}: {m.content}" for m in to_summarize
        )
        
        try:
            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{
                    "role": "user",
                    "content": f"Summarize this conversation briefly:\n{conversation_text}"
                }],
                max_tokens=300,
                temperature=0.3
            )
            self.summary = response.choices[0].message.content
            self.messages = self.messages[-self.recent_window:]
        except Exception:
            # Fallback: just trim messages
            self.messages = self.messages[-self.recent_window:]
    
    def get_messages(self) -> list[dict]:
        """Get messages with summary and important messages."""
        messages = []
        
        # Add summary if present
        if self.summary:
            messages.append({
                "role": "system",
                "content": f"Conversation summary: {self.summary}"
            })
        
        # Add important messages (deduplicated)
        recent_contents = {m.content for m in self.messages}
        for im in self.important_messages:
            if im.content not in recent_contents:
                messages.append(im.to_dict())
        
        # Add recent messages
        messages.extend([m.to_dict() for m in self.messages])
        
        return messages
    
    def clear(self) -> None:
        self.messages = []
        self.important_messages = []
        self.summary = None
    
    def get_token_count(self) -> int:
        total = sum(m.token_estimate() for m in self.messages)
        total += sum(m.token_estimate() for m in self.important_messages)
        if self.summary:
            total += len(self.summary) // 4
        return total


# =============================================================================
# 8. Memory-Enabled Agent
# =============================================================================

class MemoryAgent:
    """An agent that uses memory to maintain conversation context."""
    
    def __init__(
        self, 
        memory: BaseMemory,
        model: str = "gpt-4-turbo-preview",
        system_prompt: str = "You are a helpful assistant."
    ):
        self.memory = memory
        self.model = model
        self.system_prompt = system_prompt
    
    def chat(self, user_input: str) -> str:
        """Process user input and return response."""
        # Add user message to memory
        self.memory.add_message(Message(role="user", content=user_input))
        
        # Build messages for API call
        messages = [
            {"role": "system", "content": self.system_prompt},
            *self.memory.get_messages()
        ]
        
        # Get response
        response = client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.7
        )
        
        assistant_response = response.choices[0].message.content
        
        # Add assistant response to memory
        self.memory.add_message(Message(role="assistant", content=assistant_response))
        
        return assistant_response
    
    def get_memory_stats(self) -> dict:
        """Get current memory statistics."""
        return {
            "token_count": self.memory.get_token_count(),
            "message_count": len(self.memory.get_messages())
        }


# =============================================================================
# 9. Demonstration
# =============================================================================

def demonstrate_memory_types():
    """Compare different memory implementations."""
    
    print("=" * 60)
    print("MEMORY SYSTEMS COMPARISON")
    print("=" * 60)
    
    # Create test messages
    test_messages = [
        Message(role="user", content="Hi, my name is Alice."),
        Message(role="assistant", content="Hello Alice! Nice to meet you."),
        Message(role="user", content="I'm working on an AI project."),
        Message(role="assistant", content="That sounds exciting! What kind of AI project?"),
        Message(role="user", content="Building an autonomous agent system."),
        Message(role="assistant", content="Fascinating! Agent systems are very powerful."),
        Message(role="user", content="IMPORTANT: Remember I need it done by Friday."),
        Message(role="assistant", content="Noted! I'll remember the Friday deadline."),
        Message(role="user", content="Can you help me with the planning?"),
        Message(role="assistant", content="Of course! Let's break it down into steps."),
    ]
    
    # Test each memory type
    memories = {
        "Buffer Memory": BufferMemory(),
        "Sliding Window (5)": SlidingWindowMemory(window_size=5),
        "Token Limited (500)": TokenLimitedMemory(max_tokens=500),
    }
    
    for name, memory in memories.items():
        print(f"\n📝 {name}")
        print("-" * 40)
        
        for msg in test_messages:
            memory.add_message(msg)
        
        messages = memory.get_messages()
        print(f"   Messages kept: {len(messages)}")
        print(f"   Token estimate: {memory.get_token_count()}")
        print(f"   First message: {messages[0]['content'][:50]}...")
        print(f"   Last message: {messages[-1]['content'][:50]}...")


if __name__ == "__main__":
    demonstrate_memory_types()
