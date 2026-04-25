"""
Module 4.2: AI Copilot
======================

An AI copilot that assists developers in real time:
- Code completion and generation
- Code review and bug detection
- Refactoring suggestions
- Documentation generation
- Test generation
- Pair programming via conversation

Design pattern: context-aware agent with rolling conversation,
code indexing, and specialised tools per task type.
"""

import os
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

try:
    from openai import OpenAI
    from dotenv import load_dotenv
    load_dotenv()
    _client = OpenAI(api_key=os.getenv("OPENAI_API_KEY")) if os.getenv("OPENAI_API_KEY") else None
    _openai_available = True
except ImportError:
    _openai_available = False
    _client = None
    OpenAI = None

client = _client  # backward compat


# =============================================================================
# 1. Data Models
# =============================================================================

class CopilotAction(Enum):
    COMPLETE    = "complete"       # autocomplete code
    REVIEW      = "review"         # review for bugs / issues
    REFACTOR    = "refactor"       # improve code quality
    DOCUMENT    = "document"       # generate docstrings / comments
    TEST        = "test"           # write unit tests
    EXPLAIN     = "explain"        # explain what code does
    FIX         = "fix"            # fix a specific bug
    CHAT        = "chat"           # free-form pair programming


@dataclass
class CodeContext:
    """Represents the current coding context."""
    language: str = "python"
    filename: str = "untitled.py"
    code: str = ""
    cursor_line: int = 0
    selected_text: str = ""
    error_message: str = ""
    project_description: str = ""
    recent_files: List[str] = field(default_factory=list)


@dataclass
class CopilotResponse:
    """Structured response from the copilot."""
    action: CopilotAction
    content: str                        # main output (code / explanation)
    explanation: str = ""               # why this change was made
    issues: List[Dict[str, Any]] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)
    tests: str = ""
    docs: str = ""
    confidence: float = 1.0
    tokens_used: int = 0
    latency_ms: float = 0.0

    def print(self):
        print(f"\n{'='*55}")
        print(f"Action: {self.action.value.upper()}")
        print(f"{'='*55}")
        if self.content:
            print(self.content)
        if self.explanation:
            print(f"\n💡 Explanation: {self.explanation}")
        if self.issues:
            print(f"\n⚠️  Issues found:")
            for iss in self.issues:
                sev = iss.get("severity", "info")
                icon = {"error": "❌", "warning": "⚠️", "info": "ℹ️"}.get(sev, "•")
                print(f"  {icon} [{iss.get('line','?')}] {iss.get('message')}")
        if self.suggestions:
            print(f"\n✅ Suggestions:")
            for s in self.suggestions:
                print(f"  • {s}")
        if self.tests:
            print(f"\n🧪 Tests:\n{self.tests}")
        print(f"\n[{self.tokens_used} tokens | {self.latency_ms:.0f}ms | confidence={self.confidence:.0%}]")


# =============================================================================
# 2. Copilot Tools
# =============================================================================

COPILOT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "complete_code",
            "description": "Complete or extend the given code at the cursor position",
            "parameters": {
                "type": "object",
                "properties": {
                    "completion": {"type": "string", "description": "The code completion to insert"},
                    "explanation": {"type": "string", "description": "Brief explanation of the completion"},
                },
                "required": ["completion"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "review_code",
            "description": "Review code and return structured list of issues",
            "parameters": {
                "type": "object",
                "properties": {
                    "issues": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "line":     {"type": "integer"},
                                "severity": {"type": "string", "enum": ["error", "warning", "info"]},
                                "message":  {"type": "string"},
                                "fix":      {"type": "string"},
                            },
                        },
                    },
                    "overall_quality": {"type": "string", "enum": ["poor", "fair", "good", "excellent"]},
                    "summary": {"type": "string"},
                },
                "required": ["issues", "summary"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "refactor_code",
            "description": "Refactor code for better quality, readability, or performance",
            "parameters": {
                "type": "object",
                "properties": {
                    "refactored_code": {"type": "string"},
                    "changes": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of changes made",
                    },
                    "explanation": {"type": "string"},
                },
                "required": ["refactored_code", "changes"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_tests",
            "description": "Generate unit tests for the given code",
            "parameters": {
                "type": "object",
                "properties": {
                    "test_code": {"type": "string", "description": "Complete test file content"},
                    "test_cases": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of test case descriptions",
                    },
                },
                "required": ["test_code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_docs",
            "description": "Generate docstrings and inline documentation",
            "parameters": {
                "type": "object",
                "properties": {
                    "documented_code": {"type": "string"},
                    "summary": {"type": "string"},
                },
                "required": ["documented_code"],
            },
        },
    },
]


# =============================================================================
# 3. AI Copilot
# =============================================================================

class AICopilot:
    """
    Developer AI copilot with context-aware assistance.

    Features:
    - Maintains conversation history (rolling window)
    - Context-aware completions using file + error info
    - Structured outputs via function calling
    - Support for multiple languages
    - Streaming for long responses
    """

    SYSTEM_PROMPT = """You are an expert AI programming assistant (copilot).

You help developers by:
- Completing code intelligently based on context
- Reviewing code for bugs, security issues, and best practices
- Refactoring code for clarity and performance
- Writing comprehensive tests
- Generating accurate documentation
- Explaining complex code in plain language
- Fixing bugs with clear explanations

Guidelines:
- Always match the code style and conventions of the existing code
- Prefer idiomatic patterns for the language
- Explain your reasoning concisely
- Point out potential issues even when not asked
- Language: {language}
- Project: {project}"""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        max_history: int = 20,
    ):
        self.model = model
        self.max_history = max_history
        self.conversation: List[Dict[str, str]] = []
        self.context: Optional[CodeContext] = None

    def set_context(self, ctx: CodeContext):
        """Update the current code context."""
        self.context = ctx

    def _build_system(self) -> str:
        ctx = self.context or CodeContext()
        return self.SYSTEM_PROMPT.format(
            language=ctx.language,
            project=ctx.project_description or "general development",
        )

    def _build_code_block(self) -> str:
        ctx = self.context
        if not ctx or not ctx.code:
            return ""

        parts = [f"File: {ctx.filename}", f"Language: {ctx.language}"]
        if ctx.project_description:
            parts.append(f"Project: {ctx.project_description}")
        parts.append(f"\n```{ctx.language}")
        parts.append(ctx.code)
        parts.append("```")

        if ctx.cursor_line:
            parts.append(f"\nCursor is at line {ctx.cursor_line}.")
        if ctx.selected_text:
            parts.append(f"\nSelected text:\n```\n{ctx.selected_text}\n```")
        if ctx.error_message:
            parts.append(f"\nCurrent error:\n{ctx.error_message}")

        return "\n".join(parts)

    def _trim_history(self):
        """Keep conversation within token limit."""
        if len(self.conversation) > self.max_history:
            # Keep system context, drop oldest user/assistant pairs
            self.conversation = self.conversation[-(self.max_history):]

    def _call_llm(
        self,
        user_message: str,
        tools: List[Dict] = None,
        tool_choice: str = "auto",
    ) -> Any:
        import time
        self.conversation.append({"role": "user", "content": user_message})
        self._trim_history()

        messages = [
            {"role": "system", "content": self._build_system()},
            *self.conversation,
        ]

        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.2,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice

        start = time.time()
        response = client.chat.completions.create(**kwargs)
        latency_ms = (time.time() - start) * 1000

        msg = response.choices[0].message
        tokens = response.usage.total_tokens

        # Add assistant response to history
        self.conversation.append({
            "role": "assistant",
            "content": msg.content or "",
        })

        return msg, tokens, latency_ms

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def complete(self, prompt: str = None) -> CopilotResponse:
        """Complete code at the current cursor position."""
        ctx_block = self._build_code_block()
        user_msg = f"{ctx_block}\n\nComplete the code at the cursor position."
        if prompt:
            user_msg += f" {prompt}"

        msg, tokens, latency = self._call_llm(
            user_msg,
            tools=[COPILOT_TOOLS[0]],
            tool_choice={"type": "function", "function": {"name": "complete_code"}},
        )

        if msg.tool_calls:
            args = json.loads(msg.tool_calls[0].function.arguments)
            return CopilotResponse(
                action=CopilotAction.COMPLETE,
                content=args.get("completion", ""),
                explanation=args.get("explanation", ""),
                tokens_used=tokens,
                latency_ms=latency,
            )

        return CopilotResponse(
            action=CopilotAction.COMPLETE,
            content=msg.content or "",
            tokens_used=tokens,
            latency_ms=latency,
        )

    def review(self, code: str = None) -> CopilotResponse:
        """Review code for issues."""
        if code:
            ctx = self.context or CodeContext()
            ctx.code = code
            self.context = ctx

        ctx_block = self._build_code_block()
        user_msg = f"{ctx_block}\n\nReview this code for bugs, security issues, performance problems, and best practice violations."

        msg, tokens, latency = self._call_llm(
            user_msg,
            tools=[COPILOT_TOOLS[1]],
            tool_choice={"type": "function", "function": {"name": "review_code"}},
        )

        if msg.tool_calls:
            args = json.loads(msg.tool_calls[0].function.arguments)
            return CopilotResponse(
                action=CopilotAction.REVIEW,
                content=args.get("summary", ""),
                issues=args.get("issues", []),
                suggestions=[f"Overall quality: {args.get('overall_quality', 'unknown')}"],
                tokens_used=tokens,
                latency_ms=latency,
            )

        return CopilotResponse(
            action=CopilotAction.REVIEW,
            content=msg.content or "",
            tokens_used=tokens,
            latency_ms=latency,
        )

    def refactor(self, instructions: str = "") -> CopilotResponse:
        """Refactor the current code."""
        ctx_block = self._build_code_block()
        user_msg = f"{ctx_block}\n\nRefactor this code."
        if instructions:
            user_msg += f" Focus on: {instructions}"

        msg, tokens, latency = self._call_llm(
            user_msg,
            tools=[COPILOT_TOOLS[2]],
            tool_choice={"type": "function", "function": {"name": "refactor_code"}},
        )

        if msg.tool_calls:
            args = json.loads(msg.tool_calls[0].function.arguments)
            return CopilotResponse(
                action=CopilotAction.REFACTOR,
                content=args.get("refactored_code", ""),
                explanation=args.get("explanation", ""),
                suggestions=args.get("changes", []),
                tokens_used=tokens,
                latency_ms=latency,
            )

        return CopilotResponse(
            action=CopilotAction.REFACTOR,
            content=msg.content or "",
            tokens_used=tokens,
            latency_ms=latency,
        )

    def write_tests(self, framework: str = "pytest") -> CopilotResponse:
        """Generate unit tests for the current code."""
        ctx_block = self._build_code_block()
        user_msg = (
            f"{ctx_block}\n\n"
            f"Write comprehensive unit tests using {framework}. "
            "Include edge cases, error cases, and happy path tests."
        )

        msg, tokens, latency = self._call_llm(
            user_msg,
            tools=[COPILOT_TOOLS[3]],
            tool_choice={"type": "function", "function": {"name": "generate_tests"}},
        )

        if msg.tool_calls:
            args = json.loads(msg.tool_calls[0].function.arguments)
            return CopilotResponse(
                action=CopilotAction.TEST,
                content=args.get("test_code", ""),
                tests=args.get("test_code", ""),
                suggestions=args.get("test_cases", []),
                tokens_used=tokens,
                latency_ms=latency,
            )

        return CopilotResponse(
            action=CopilotAction.TEST,
            content=msg.content or "",
            tokens_used=tokens,
            latency_ms=latency,
        )

    def document(self) -> CopilotResponse:
        """Generate documentation for the current code."""
        ctx_block = self._build_code_block()
        user_msg = (
            f"{ctx_block}\n\n"
            "Add comprehensive docstrings and inline comments. "
            "Follow the Google/NumPy docstring style."
        )

        msg, tokens, latency = self._call_llm(
            user_msg,
            tools=[COPILOT_TOOLS[4]],
            tool_choice={"type": "function", "function": {"name": "generate_docs"}},
        )

        if msg.tool_calls:
            args = json.loads(msg.tool_calls[0].function.arguments)
            return CopilotResponse(
                action=CopilotAction.DOCUMENT,
                content=args.get("documented_code", ""),
                docs=args.get("documented_code", ""),
                explanation=args.get("summary", ""),
                tokens_used=tokens,
                latency_ms=latency,
            )

        return CopilotResponse(
            action=CopilotAction.DOCUMENT,
            content=msg.content or "",
            tokens_used=tokens,
            latency_ms=latency,
        )

    def explain(self, question: str = "What does this code do?") -> CopilotResponse:
        """Explain what the current code does."""
        ctx_block = self._build_code_block()
        user_msg = f"{ctx_block}\n\n{question}"

        msg, tokens, latency = self._call_llm(user_msg)

        return CopilotResponse(
            action=CopilotAction.EXPLAIN,
            content=msg.content or "",
            tokens_used=tokens,
            latency_ms=latency,
        )

    def fix(self, error_description: str = None) -> CopilotResponse:
        """Fix a bug in the current code."""
        ctx = self.context or CodeContext()
        ctx_block = self._build_code_block()

        error = error_description or ctx.error_message or "Fix any bugs in this code."
        user_msg = (
            f"{ctx_block}\n\n"
            f"Fix this issue: {error}\n"
            "Show the corrected code and explain what was wrong."
        )

        msg, tokens, latency = self._call_llm(user_msg)

        return CopilotResponse(
            action=CopilotAction.FIX,
            content=msg.content or "",
            tokens_used=tokens,
            latency_ms=latency,
        )

    def chat(self, message: str) -> CopilotResponse:
        """Free-form pair programming conversation."""
        ctx_block = self._build_code_block()
        user_msg = f"{ctx_block}\n\n{message}" if ctx_block else message

        msg, tokens, latency = self._call_llm(user_msg)

        return CopilotResponse(
            action=CopilotAction.CHAT,
            content=msg.content or "",
            tokens_used=tokens,
            latency_ms=latency,
        )

    def reset_conversation(self):
        """Clear conversation history (new session)."""
        self.conversation = []


# =============================================================================
# 4. Demo
# =============================================================================

SAMPLE_CODE_WITH_BUGS = '''
def calculate_average(numbers):
    total = 0
    for n in numbers:
        total = total + n
    average = total / len(numbers)
    return average

def find_user(users, user_id):
    for user in users:
        if user["id"] == user_id:
            return user

def process_data(data):
    results = []
    for item in data:
        if item > 0:
            results.append(item * 2)
    return results
'''

SAMPLE_CODE_FOR_DOCS = '''
def binary_search(arr, target):
    left, right = 0, len(arr) - 1
    while left <= right:
        mid = (left + right) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    return -1
'''


def main():
    print("=" * 55)
    print("AI COPILOT — Developer Assistant")
    print("=" * 55)

    copilot = AICopilot(model="gpt-4o-mini")

    # Set code context
    ctx = CodeContext(
        language="python",
        filename="utils.py",
        code=SAMPLE_CODE_WITH_BUGS,
        project_description="Data processing utility library",
    )
    copilot.set_context(ctx)

    print("\n📌 CODE REVIEW")
    print("-" * 40)
    print("Code under review:")
    print(SAMPLE_CODE_WITH_BUGS)

    review = copilot.review()
    review.print()

    print("\n\n📌 DOCUMENTATION GENERATION")
    print("-" * 40)
    ctx2 = CodeContext(
        language="python",
        filename="search.py",
        code=SAMPLE_CODE_FOR_DOCS,
        project_description="Algorithm library",
    )
    copilot.set_context(ctx2)

    docs = copilot.document()
    docs.print()

    print("\n\n📌 TEST GENERATION")
    print("-" * 40)
    tests = copilot.write_tests(framework="pytest")
    tests.print()

    print("\n\n📌 CHAT (pair programming)")
    print("-" * 40)
    response = copilot.chat(
        "What would be the time and space complexity of binary_search? "
        "And when should I prefer it over linear search?"
    )
    response.print()

    print("\n\n📌 AVAILABLE ACTIONS:")
    print("-" * 40)
    for action in CopilotAction:
        print(f"  copilot.{action.value}() — {action.name.title()}")


if __name__ == "__main__":
    main()
