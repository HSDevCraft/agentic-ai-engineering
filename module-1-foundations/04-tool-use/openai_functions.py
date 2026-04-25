"""
Module 1.4: Tool Use - OpenAI Function Calling
==============================================

This file demonstrates how to implement tool use with OpenAI's function calling API.
This is a fundamental building block for agentic systems.
"""

import os
import json
from typing import Callable, Any
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# =============================================================================
# 1. Define Tools (Functions the Agent Can Call)
# =============================================================================

def get_current_weather(location: str, unit: str = "celsius") -> dict:
    """Get the current weather for a location (simulated)."""
    # In production, this would call a real weather API
    weather_data = {
        "new york": {"temp": 22, "condition": "Sunny", "humidity": 45},
        "london": {"temp": 15, "condition": "Cloudy", "humidity": 70},
        "tokyo": {"temp": 28, "condition": "Humid", "humidity": 80},
        "paris": {"temp": 18, "condition": "Partly Cloudy", "humidity": 55},
    }
    
    location_lower = location.lower()
    if location_lower in weather_data:
        data = weather_data[location_lower]
        temp = data["temp"] if unit == "celsius" else (data["temp"] * 9/5) + 32
        return {
            "location": location,
            "temperature": temp,
            "unit": unit,
            "condition": data["condition"],
            "humidity": data["humidity"]
        }
    return {"error": f"Weather data not available for {location}"}


def calculate(expression: str) -> dict:
    """
    Safely evaluate a mathematical expression using AST (never eval()).
    
    Security: Uses ast.literal_eval + safe operators instead of eval().
    eval() is dangerous — it can execute arbitrary Python code:
      calculate("__import__('os').system('rm -rf /')")  # CATASTROPHIC
    """
    import ast
    import operator
    
    # Whitelist of safe operators
    SAFE_OPERATORS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
    }
    
    def _eval_node(node):
        if isinstance(node, ast.Constant):  # Numbers
            return node.value
        elif isinstance(node, ast.BinOp):   # Binary operations (+, -, *, /)
            op_type = type(node.op)
            if op_type not in SAFE_OPERATORS:
                raise ValueError(f"Operator {op_type.__name__} not allowed")
            left = _eval_node(node.left)
            right = _eval_node(node.right)
            # Prevent large power computations (DoS)
            if isinstance(node.op, ast.Pow) and right > 1000:
                raise ValueError("Exponent too large (max 1000)")
            return SAFE_OPERATORS[op_type](left, right)
        elif isinstance(node, ast.UnaryOp):  # Unary - and +
            op_type = type(node.op)
            if op_type not in SAFE_OPERATORS:
                raise ValueError(f"Operator {op_type.__name__} not allowed")
            return SAFE_OPERATORS[op_type](_eval_node(node.operand))
        else:
            raise ValueError(f"Unsafe expression node: {type(node).__name__}")
    
    try:
        # Length guard (prevent parsing huge inputs)
        if len(expression) > 200:
            return {"error": "Expression too long (max 200 characters)"}
        
        tree = ast.parse(expression, mode='eval')
        result = _eval_node(tree.body)
        
        # Check for overflow
        if isinstance(result, float) and (result != result or abs(result) == float('inf')):
            return {"error": "Result is undefined (NaN or Infinity)"}
        
        return {"expression": expression, "result": round(float(result), 10)}
    
    except ZeroDivisionError:
        return {"error": "Division by zero"}
    except ValueError as e:
        return {"error": f"Invalid expression: {str(e)}"}
    except SyntaxError:
        return {"error": "Invalid syntax in expression"}
    except Exception as e:
        return {"error": f"Calculation failed: {str(e)}"}


def search_database(query: str, limit: int = 5) -> dict:
    """Search a simulated database (placeholder for real implementation)."""
    # In production, this would query a real database
    mock_results = [
        {"id": 1, "title": "Introduction to AI Agents", "relevance": 0.95},
        {"id": 2, "title": "Building LLM Applications", "relevance": 0.87},
        {"id": 3, "title": "Tool Use in Language Models", "relevance": 0.82},
    ]
    return {
        "query": query,
        "results": mock_results[:limit],
        "total_found": len(mock_results)
    }


# =============================================================================
# 2. Tool Definitions (JSON Schema for OpenAI)
# =============================================================================

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": "Get the current weather in a given location. Use this when the user asks about weather conditions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city name, e.g., 'New York', 'London', 'Tokyo'"
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "The temperature unit to use"
                    }
                },
                "required": ["location"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Perform mathematical calculations. Use this for any math operations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The mathematical expression to evaluate, e.g., '2 + 2', '15 * 0.18'"
                    }
                },
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_database",
            "description": "Search the knowledge database for relevant information.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query"
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of results to return",
                        "default": 5
                    }
                },
                "required": ["query"]
            }
        }
    }
]


# =============================================================================
# 3. Tool Registry with Validation, Retry, and Audit Logging
# =============================================================================

import time
import threading
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

@dataclass
class ToolExecution:
    """Audit record for a single tool call."""
    tool_name: str
    arguments: dict
    result: Any
    success: bool
    duration_ms: float
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    error: Optional[str] = None


class ToolRegistry:
    """
    Production-grade tool registry with:
    - Input validation before execution
    - Per-tool execution tracking
    - Rate limiting per tool
    - Audit logging
    - Output truncation (prevent huge results flooding context)
    """
    
    MAX_OUTPUT_CHARS = 4000  # Truncate results larger than this
    MAX_CALLS_PER_TOOL = 10  # Per-session limit
    
    def __init__(self):
        self._tools: dict[str, Callable] = {}
        self._call_counts: dict[str, int] = {}
        self._audit_log: list[ToolExecution] = []
        self._lock = threading.Lock()
    
    def register(self, name: str, fn: Callable):
        """Register a tool function."""
        self._tools[name] = fn
        self._call_counts[name] = 0
    
    def execute(self, tool_name: str, tool_args: dict) -> Any:
        """
        Execute a tool with validation, rate limiting, and audit logging.
        
        Returns tool result or error dict. Never raises exceptions.
        """
        # 1. Check tool exists
        if tool_name not in self._tools:
            return {"error": f"Unknown tool '{tool_name}'. Available: {list(self._tools.keys())}"}
        
        # 2. Rate limit check
        with self._lock:
            if self._call_counts.get(tool_name, 0) >= self.MAX_CALLS_PER_TOOL:
                return {"error": f"Tool '{tool_name}' rate limit exceeded ({self.MAX_CALLS_PER_TOOL} calls/session)"}
            self._call_counts[tool_name] = self._call_counts.get(tool_name, 0) + 1
        
        # 3. Execute with timing
        start = time.monotonic()
        success = True
        error = None
        
        try:
            result = self._tools[tool_name](**tool_args)
        except TypeError as e:
            # Wrong argument types or missing required args
            result = {"error": f"Invalid arguments for '{tool_name}': {e}"}
            success = False
            error = str(e)
        except Exception as e:
            result = {"error": f"Tool '{tool_name}' failed: {type(e).__name__}: {e}"}
            success = False
            error = str(e)
        
        duration_ms = (time.monotonic() - start) * 1000
        
        # 4. Truncate large outputs
        result_str = json.dumps(result)
        if len(result_str) > self.MAX_OUTPUT_CHARS:
            result = {"result_truncated": result_str[:self.MAX_OUTPUT_CHARS] + "...[truncated]",
                      "original_length": len(result_str)}
        
        # 5. Audit log
        self._audit_log.append(ToolExecution(
            tool_name=tool_name,
            arguments={k: "[REDACTED]" if k in ("password", "api_key", "secret") else v
                       for k, v in tool_args.items()},
            result=result,
            success=success,
            duration_ms=duration_ms,
            error=error
        ))
        
        return result
    
    def get_stats(self) -> dict:
        """Get execution statistics per tool."""
        stats = {}
        for record in self._audit_log:
            if record.tool_name not in stats:
                stats[record.tool_name] = {"calls": 0, "errors": 0, "avg_ms": 0}
            s = stats[record.tool_name]
            s["calls"] += 1
            if not record.success:
                s["errors"] += 1
            s["avg_ms"] = (s["avg_ms"] * (s["calls"] - 1) + record.duration_ms) / s["calls"]
        return stats


# Global registry instance
registry = ToolRegistry()
registry.register("get_current_weather", get_current_weather)
registry.register("calculate", calculate)
registry.register("search_database", search_database)

# Backward-compatible function
def execute_tool(tool_name: str, tool_args: dict) -> Any:
    """Execute a tool via the registry."""
    return registry.execute(tool_name, tool_args)


# =============================================================================
# 4. Agent with Tool Use: Production Loop with Retry + Cost Tracking
# =============================================================================

@dataclass
class AgentRunResult:
    """Structured result from an agent run."""
    response: str
    iterations: int
    tool_calls_made: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    success: bool
    error: Optional[str] = None


MODEL_PRICING = {
    "gpt-4o":       {"in": 0.005,   "out": 0.015},
    "gpt-4o-mini":  {"in": 0.00015, "out": 0.0006},
    "gpt-4-turbo":  {"in": 0.01,    "out": 0.03},
}


class ToolUsingAgent:
    """
    Production agent with:
    - Retry with backoff on rate limit / transient errors
    - Cost tracking per run
    - Max iteration safety bound
    - Tool call count tracking
    - Streaming support (optional)
    """
    
    def __init__(
        self,
        model: str = "gpt-4o-mini",
        max_iterations: int = 10,
        max_tool_calls: int = 20,
        budget_usd: float = 1.0
    ):
        self.model = model
        self.max_iterations = max_iterations
        self.max_tool_calls = max_tool_calls
        self.budget_usd = budget_usd
        
        self.system_prompt = """You are a helpful assistant with access to tools.

Available tools:
- get_current_weather(location, unit): Get current weather for a city
- calculate(expression): Safely evaluate math expressions
- search_database(query, limit): Search the knowledge base

Rules:
- ALWAYS use tools for factual lookups and calculations — never guess
- If a tool fails, try a different approach or explain what you tried
- Be concise in your final response"""
    
    def _call_llm_with_retry(self, messages: list, max_retries: int = 3) -> Any:
        """Call LLM with exponential backoff on transient errors."""
        import time
        
        for attempt in range(max_retries + 1):
            try:
                return client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=TOOLS,
                    tool_choice="auto",
                    max_tokens=2000,
                    temperature=0.1  # Low temperature for reliable tool selection
                )
            except Exception as e:
                error_str = str(e).lower()
                
                # Rate limit: back off and retry
                if "rate_limit" in error_str or "429" in error_str:
                    if attempt < max_retries:
                        wait = (2 ** attempt) + (0.1 * attempt)  # Exponential backoff
                        print(f"  ⏳ Rate limited. Retrying in {wait:.1f}s...")
                        time.sleep(wait)
                        continue
                
                # Non-retryable errors
                raise
        
        raise RuntimeError(f"LLM call failed after {max_retries} retries")
    
    def run(self, user_message: str) -> AgentRunResult:
        """
        Run the agent with full production guardrails.
        
        Returns AgentRunResult with response, stats, and cost.
        Never raises — errors are captured in the result.
        """
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_message}
        ]
        
        total_input_tokens = 0
        total_output_tokens = 0
        tool_calls_made = 0
        pricing = MODEL_PRICING.get(self.model, {"in": 0.001, "out": 0.002})
        
        try:
            for iteration in range(self.max_iterations):
                # Safety: check total tool calls
                if tool_calls_made >= self.max_tool_calls:
                    return AgentRunResult(
                        response="Stopped: too many tool calls.",
                        iterations=iteration,
                        tool_calls_made=tool_calls_made,
                        input_tokens=total_input_tokens,
                        output_tokens=total_output_tokens,
                        cost_usd=(total_input_tokens * pricing["in"] + total_output_tokens * pricing["out"]) / 1000,
                        success=False,
                        error="max_tool_calls exceeded"
                    )
                
                response = self._call_llm_with_retry(messages)
                msg = response.choices[0].message
                
                # Track token usage
                total_input_tokens += response.usage.prompt_tokens
                total_output_tokens += response.usage.completion_tokens
                current_cost = (total_input_tokens * pricing["in"] + total_output_tokens * pricing["out"]) / 1000
                
                # Budget guard
                if current_cost > self.budget_usd:
                    return AgentRunResult(
                        response="Budget limit reached.",
                        iterations=iteration,
                        tool_calls_made=tool_calls_made,
                        input_tokens=total_input_tokens,
                        output_tokens=total_output_tokens,
                        cost_usd=current_cost,
                        success=False,
                        error=f"budget_exceeded (${current_cost:.4f} > ${self.budget_usd})"
                    )
                
                finish_reason = response.choices[0].finish_reason
                
                # Done: no tool calls
                if finish_reason == "stop" or not msg.tool_calls:
                    return AgentRunResult(
                        response=msg.content or "",
                        iterations=iteration + 1,
                        tool_calls_made=tool_calls_made,
                        input_tokens=total_input_tokens,
                        output_tokens=total_output_tokens,
                        cost_usd=current_cost,
                        success=True
                    )
                
                # Execute tool calls (may be parallel)
                messages.append(msg.model_dump(exclude_none=False))
                
                for tc in msg.tool_calls:
                    tool_calls_made += 1
                    tool_name = tc.function.name
                    
                    try:
                        tool_args = json.loads(tc.function.arguments)
                    except json.JSONDecodeError:
                        tool_args = {}
                        result = {"error": "Agent provided malformed JSON arguments"}
                    else:
                        print(f"  🔧 {tool_name}({json.dumps(tool_args, separators=(',',':'))[:80]})")
                        result = execute_tool(tool_name, tool_args)
                        print(f"     → {str(result)[:100]}")
                    
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result)
                    })
            
            # Exhausted iterations
            return AgentRunResult(
                response="Could not complete task within iteration limit.",
                iterations=self.max_iterations,
                tool_calls_made=tool_calls_made,
                input_tokens=total_input_tokens,
                output_tokens=total_output_tokens,
                cost_usd=(total_input_tokens * pricing["in"] + total_output_tokens * pricing["out"]) / 1000,
                success=False,
                error="max_iterations exceeded"
            )
        
        except Exception as e:
            return AgentRunResult(
                response=f"Agent error: {type(e).__name__}",
                iterations=0,
                tool_calls_made=tool_calls_made,
                input_tokens=total_input_tokens,
                output_tokens=total_output_tokens,
                cost_usd=0.0,
                success=False,
                error=str(e)
            )


# =============================================================================
# 5. Demos: Multiple Real-World Use Cases
# =============================================================================

def demo_parallel_tool_calls():
    """
    Demo 1: Parallel tool calls
    GPT-4o and Claude 3.5 can call multiple tools simultaneously.
    This query triggers weather (×2) + calculate simultaneously.
    """
    agent = ToolUsingAgent(model="gpt-4o-mini")
    query = "What's the weather in New York and London, and what's 15% of 85?"
    
    print("=" * 60)
    print("DEMO 1: Parallel Tool Calls")
    print("=" * 60)
    print(f"Query: {query}\n")
    
    result = agent.run(query)
    print(f"\nResponse: {result.response}")
    print(f"Stats: {result.iterations} iterations, {result.tool_calls_made} tool calls, ${result.cost_usd:.5f}")


def demo_multi_step_reasoning():
    """
    Demo 2: Multi-step reasoning where each step builds on the previous.
    Agent must: look up weather → convert temperature → calculate clothing budget.
    """
    agent = ToolUsingAgent(model="gpt-4o-mini")
    query = (
        "The weather in Tokyo is in Celsius. "
        "Convert it to Fahrenheit, then calculate a $50 budget with 20% tax."
    )
    
    print("\n" + "=" * 60)
    print("DEMO 2: Multi-Step Reasoning")
    print("=" * 60)
    print(f"Query: {query}\n")
    
    result = agent.run(query)
    print(f"\nResponse: {result.response}")
    print(f"Stats: {result.iterations} iterations, ${result.cost_usd:.5f}")


def demo_edge_cases_calculator():
    """
    Demo 3: Edge cases in the calculator.
    Shows production-grade error handling.
    """
    print("\n" + "=" * 60)
    print("DEMO 3: Calculator Edge Cases")
    print("=" * 60)
    
    test_cases = [
        ("2 + 2",                    "Basic arithmetic"),
        ("10 / 0",                   "Division by zero"),
        ("2 ** 1000",                "Exponent too large (DoS protection)"),
        ("__import__('os').system",  "Code injection attempt (should block)"),
        ("(((1+1)))",               "Nested parentheses"),
        ("1.5 * 2.7",               "Float arithmetic"),
        ("A" * 250,                  "Input too long"),
        ("",                         "Empty expression"),
    ]
    
    for expr, description in test_cases:
        result = calculate(expr[:200])  # Enforce max length
        status = "✓" if "result" in result else "✗"
        print(f"  {status} {description:40s} → {str(result)[:60]}")


def demo_tool_registry_stats():
    """
    Demo 4: Tool registry stats and audit log.
    Shows observability in a production tool system.
    """
    print("\n" + "=" * 60)
    print("DEMO 4: Tool Registry Audit Log")
    print("=" * 60)
    
    # Make some tool calls
    registry.execute("calculate", {"expression": "10 + 5"})
    registry.execute("calculate", {"expression": "20 * 3"})
    registry.execute("get_current_weather", {"location": "Tokyo"})
    registry.execute("search_database", {"query": "AI agents"})
    registry.execute("calculate", {"expression": "10 / 0"})  # Will fail
    
    stats = registry.get_stats()
    print("\nTool execution statistics:")
    for tool_name, s in stats.items():
        error_rate = s['errors'] / s['calls'] if s['calls'] > 0 else 0
        print(f"  {tool_name:25s}: {s['calls']} calls, {s['errors']} errors ({error_rate:.0%}), avg {s['avg_ms']:.1f}ms")


# =============================================================================
# 6. Best Practices for Tool Design
# =============================================================================

"""
BEST PRACTICES FOR DESIGNING TOOLS:

1. CLEAR DESCRIPTIONS
   - Write detailed descriptions explaining when to use each tool
   - Include examples in descriptions if helpful

2. PROPER TYPING
   - Use specific types (string, integer, boolean)
   - Use enums for limited options
   - Specify required vs optional parameters

3. ERROR HANDLING
   - Always return structured error messages
   - Never let tools raise unhandled exceptions

4. IDEMPOTENCY
   - When possible, make tools idempotent (safe to call multiple times)
   - Document side effects clearly

5. GRANULARITY
   - Make tools focused on single tasks
   - Avoid tools that do too many things

6. VALIDATION
   - Validate inputs before executing
   - Return meaningful error messages for invalid inputs

EXAMPLE OF A WELL-DESIGNED TOOL:

{
    "type": "function",
    "function": {
        "name": "send_email",
        "description": "Send an email to a recipient. Use this when the user explicitly asks to send an email. This action cannot be undone.",
        "parameters": {
            "type": "object",
            "properties": {
                "to": {
                    "type": "string",
                    "description": "Email address of the recipient",
                    "format": "email"
                },
                "subject": {
                    "type": "string",
                    "description": "Email subject line (max 100 characters)"
                },
                "body": {
                    "type": "string",
                    "description": "Email body content (supports plain text)"
                },
                "priority": {
                    "type": "string",
                    "enum": ["low", "normal", "high"],
                    "description": "Email priority level",
                    "default": "normal"
                }
            },
            "required": ["to", "subject", "body"]
        }
    }
}
"""


# =============================================================================
# Main Demonstration
# =============================================================================

def main():
    print("=" * 70)
    print("OPENAI FUNCTION CALLING — PRODUCTION DEMONSTRATION")
    print("=" * 70)
    
    # Demo 3 & 4 run without API key (local tools only)
    demo_edge_cases_calculator()
    demo_tool_registry_stats()
    
    # Demos 1 & 2 require OpenAI API key
    if os.getenv("OPENAI_API_KEY"):
        demo_parallel_tool_calls()
        demo_multi_step_reasoning()
    else:
        print("\n[Set OPENAI_API_KEY in .env to run agent demos]")
        print("Local tool demos completed successfully.")


if __name__ == "__main__":
    main()
