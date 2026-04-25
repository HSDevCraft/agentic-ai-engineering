"""
Module 1.5: First Agent Project - Calculator Agent
==================================================

Build your first complete AI agent from scratch!
This agent can perform calculations, unit conversions, and financial computations.
"""

import os
import json
import math
from typing import Any, Optional
from dataclasses import dataclass

try:
    from openai import OpenAI
    from dotenv import load_dotenv
    load_dotenv()
    _client = OpenAI(api_key=os.getenv("OPENAI_API_KEY")) if os.getenv("OPENAI_API_KEY") else None
except ImportError:
    _client = None

client = _client  # backward compat


# =============================================================================
# 1. Tool Definitions
# =============================================================================

@dataclass
class ToolResult:
    """Standardized tool result format."""
    success: bool
    data: Any
    error: str | None = None


def basic_calculate(expression: str) -> ToolResult:
    """
    Perform basic arithmetic calculations using AST (safe, no eval()).
    Supports: +, -, *, /, parentheses, **, //, %
    """
    import ast
    import operator as op
    
    SAFE_OPS = {
        ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul,
        ast.Div: op.truediv, ast.Mod: op.mod, ast.Pow: op.pow,
        ast.FloorDiv: op.floordiv, ast.UAdd: op.pos, ast.USub: op.neg,
    }
    
    def _eval(node):
        if isinstance(node, ast.Constant):
            return node.value
        elif isinstance(node, ast.BinOp):
            if type(node.op) not in SAFE_OPS:
                raise ValueError(f"Unsafe operation: {type(node.op).__name__}")
            l, r = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(r) > 1000:
                raise ValueError("Exponent too large (>1000)")
            return SAFE_OPS[type(node.op)](l, r)
        elif isinstance(node, ast.UnaryOp):
            if type(node.op) not in SAFE_OPS:
                raise ValueError("Unsafe unary operation")
            return SAFE_OPS[type(node.op)](_eval(node.operand))
        else:
            raise ValueError(f"Disallowed expression node: {type(node).__name__}")
    
    try:
        if len(expression) > 200:
            return ToolResult(False, None, "Expression too long (max 200 chars)")
        result = _eval(ast.parse(expression, mode='eval').body)
        if isinstance(result, float) and (result != result or abs(result) == float('inf')):
            return ToolResult(False, None, "Result is NaN or Infinity")
        return ToolResult(True, {"expression": expression, "result": round(float(result), 10)})
    except ZeroDivisionError:
        return ToolResult(False, None, "Division by zero")
    except (ValueError, SyntaxError) as e:
        return ToolResult(False, None, f"Calculation error: {str(e)}")
    except Exception as e:
        return ToolResult(False, None, f"Unexpected error: {str(e)}")


def scientific_calculate(operation: str, value: float, value2: float | None = None) -> ToolResult:
    """
    Perform scientific calculations.
    Operations: sqrt, pow, log, log10, sin, cos, tan, factorial
    """
    try:
        operations = {
            "sqrt": lambda x, _: math.sqrt(x),
            "pow": lambda x, y: math.pow(x, y if y else 2),
            "log": lambda x, _: math.log(x),
            "log10": lambda x, _: math.log10(x),
            "sin": lambda x, _: math.sin(math.radians(x)),
            "cos": lambda x, _: math.cos(math.radians(x)),
            "tan": lambda x, _: math.tan(math.radians(x)),
            "factorial": lambda x, _: math.factorial(int(x)),
            "abs": lambda x, _: abs(x),
            "ceil": lambda x, _: math.ceil(x),
            "floor": lambda x, _: math.floor(x),
        }
        
        if operation not in operations:
            return ToolResult(False, None, f"Unknown operation: {operation}")
        
        result = operations[operation](value, value2)
        return ToolResult(True, {"operation": operation, "input": value, "result": round(result, 6)})
    except Exception as e:
        return ToolResult(False, None, f"Scientific calculation error: {str(e)}")


def convert_units(value: float, from_unit: str, to_unit: str) -> ToolResult:
    """
    Convert between common units.
    Supports: length (m, km, ft, mi), weight (kg, lb, oz), temperature (C, F, K)
    """
    conversions = {
        # Length (base: meters)
        ("m", "km"): lambda x: x / 1000,
        ("km", "m"): lambda x: x * 1000,
        ("m", "ft"): lambda x: x * 3.28084,
        ("ft", "m"): lambda x: x / 3.28084,
        ("km", "mi"): lambda x: x * 0.621371,
        ("mi", "km"): lambda x: x / 0.621371,
        
        # Weight (base: kg)
        ("kg", "lb"): lambda x: x * 2.20462,
        ("lb", "kg"): lambda x: x / 2.20462,
        ("kg", "oz"): lambda x: x * 35.274,
        ("oz", "kg"): lambda x: x / 35.274,
        
        # Temperature
        ("C", "F"): lambda x: (x * 9/5) + 32,
        ("F", "C"): lambda x: (x - 32) * 5/9,
        ("C", "K"): lambda x: x + 273.15,
        ("K", "C"): lambda x: x - 273.15,
    }
    
    key = (from_unit.upper(), to_unit.upper())
    if key not in conversions:
        # Try lowercase for length/weight
        key = (from_unit.lower(), to_unit.lower())
    
    if key not in conversions:
        return ToolResult(False, None, f"Conversion from {from_unit} to {to_unit} not supported")
    
    try:
        result = conversions[key](value)
        return ToolResult(True, {
            "original": f"{value} {from_unit}",
            "converted": f"{round(result, 4)} {to_unit}"
        })
    except Exception as e:
        return ToolResult(False, None, f"Conversion error: {str(e)}")


def calculate_percentage(value: float, percentage: float, operation: str = "of") -> ToolResult:
    """
    Perform percentage calculations.
    Operations: 'of' (X% of Y), 'increase' (Y + X%), 'decrease' (Y - X%)
    """
    try:
        if operation == "of":
            result = (percentage / 100) * value
        elif operation == "increase":
            result = value * (1 + percentage / 100)
        elif operation == "decrease":
            result = value * (1 - percentage / 100)
        else:
            return ToolResult(False, None, f"Unknown operation: {operation}")
        
        return ToolResult(True, {
            "operation": f"{percentage}% {operation} {value}",
            "result": round(result, 4)
        })
    except Exception as e:
        return ToolResult(False, None, f"Percentage calculation error: {str(e)}")


def calculate_tip(bill_amount: float, tip_percentage: float, split_ways: int = 1) -> ToolResult:
    """Calculate tip and total, optionally split between people."""
    try:
        tip = bill_amount * (tip_percentage / 100)
        total = bill_amount + tip
        per_person = total / split_ways
        
        return ToolResult(True, {
            "bill": round(bill_amount, 2),
            "tip_percentage": tip_percentage,
            "tip_amount": round(tip, 2),
            "total": round(total, 2),
            "split_ways": split_ways,
            "per_person": round(per_person, 2)
        })
    except Exception as e:
        return ToolResult(False, None, f"Tip calculation error: {str(e)}")


# =============================================================================
# 2. Tool Schema for OpenAI
# =============================================================================

CALCULATOR_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "basic_calculate",
            "description": "Perform basic arithmetic calculations with +, -, *, /, and parentheses.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Mathematical expression to evaluate, e.g., '(10 + 5) * 2'"
                    }
                },
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "scientific_calculate",
            "description": "Perform scientific calculations like square root, power, logarithm, trigonometry, factorial.",
            "parameters": {
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "enum": ["sqrt", "pow", "log", "log10", "sin", "cos", "tan", "factorial", "abs", "ceil", "floor"],
                        "description": "The scientific operation to perform"
                    },
                    "value": {
                        "type": "number",
                        "description": "The primary input value"
                    },
                    "value2": {
                        "type": "number",
                        "description": "Second value for operations like pow (optional)"
                    }
                },
                "required": ["operation", "value"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "convert_units",
            "description": "Convert between units of measurement (length: m/km/ft/mi, weight: kg/lb/oz, temperature: C/F/K).",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {
                        "type": "number",
                        "description": "The value to convert"
                    },
                    "from_unit": {
                        "type": "string",
                        "description": "Original unit (m, km, ft, mi, kg, lb, oz, C, F, K)"
                    },
                    "to_unit": {
                        "type": "string",
                        "description": "Target unit"
                    }
                },
                "required": ["value", "from_unit", "to_unit"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_percentage",
            "description": "Calculate percentages: X% of Y, increase Y by X%, or decrease Y by X%.",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {
                        "type": "number",
                        "description": "The base value"
                    },
                    "percentage": {
                        "type": "number",
                        "description": "The percentage value"
                    },
                    "operation": {
                        "type": "string",
                        "enum": ["of", "increase", "decrease"],
                        "description": "Type of percentage calculation",
                        "default": "of"
                    }
                },
                "required": ["value", "percentage"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_tip",
            "description": "Calculate tip amount, total bill, and per-person amount for splitting.",
            "parameters": {
                "type": "object",
                "properties": {
                    "bill_amount": {
                        "type": "number",
                        "description": "The bill amount before tip"
                    },
                    "tip_percentage": {
                        "type": "number",
                        "description": "Tip percentage (e.g., 15, 18, 20)"
                    },
                    "split_ways": {
                        "type": "integer",
                        "description": "Number of people to split the bill",
                        "default": 1
                    }
                },
                "required": ["bill_amount", "tip_percentage"]
            }
        }
    }
]


# =============================================================================
# 3. Tool Registry
# =============================================================================

TOOL_REGISTRY = {
    "basic_calculate": basic_calculate,
    "scientific_calculate": scientific_calculate,
    "convert_units": convert_units,
    "calculate_percentage": calculate_percentage,
    "calculate_tip": calculate_tip,
}


# =============================================================================
# 4. Calculator Agent Class
# =============================================================================

class CalculatorAgent:
    """
    An AI-powered calculator agent that can perform various calculations.
    
    This demonstrates the core agent loop:
    1. Receive user input
    2. LLM decides which tool(s) to use
    3. Execute tools
    4. LLM formulates response
    """
    
    def __init__(self, model: str = "gpt-4-turbo-preview"):
        self.model = model
        self.conversation_history = []
        self.system_prompt = """You are a helpful calculator assistant with access to various calculation tools.

Your capabilities include:
- Basic arithmetic (add, subtract, multiply, divide)
- Scientific calculations (square root, powers, logarithms, trigonometry)
- Unit conversions (length, weight, temperature)
- Percentage calculations
- Tip calculations with bill splitting

Guidelines:
- Always use the appropriate tool for calculations - never calculate in your head
- For complex expressions, break them down if needed
- Explain your calculations clearly
- If a request is ambiguous, ask for clarification
- Round results appropriately for the context"""
    
    def _execute_tool(self, tool_name: str, tool_args: dict) -> dict:
        """Execute a tool and return the result."""
        if tool_name not in TOOL_REGISTRY:
            return {"error": f"Unknown tool: {tool_name}"}
        
        result = TOOL_REGISTRY[tool_name](**tool_args)
        
        if result.success:
            return result.data
        else:
            return {"error": result.error}
    
    def chat(self, user_message: str) -> str:
        """Process a user message and return a response."""
        
        # Add user message to history
        self.conversation_history.append({
            "role": "user",
            "content": user_message
        })
        
        # Prepare messages for API call
        messages = [
            {"role": "system", "content": self.system_prompt},
            *self.conversation_history
        ]
        
        # Agent loop (max 5 iterations to prevent infinite loops)
        for _ in range(5):
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=CALCULATOR_TOOLS,
                tool_choice="auto"
            )
            
            assistant_message = response.choices[0].message
            
            # Check if tools need to be called
            if assistant_message.tool_calls:
                # Add assistant message with tool calls
                messages.append({
                    "role": "assistant",
                    "content": assistant_message.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments
                            }
                        }
                        for tc in assistant_message.tool_calls
                    ]
                })
                
                # Execute each tool
                for tool_call in assistant_message.tool_calls:
                    tool_name = tool_call.function.name
                    tool_args = json.loads(tool_call.function.arguments)
                    
                    print(f"  🔧 Using: {tool_name}({tool_args})")
                    result = self._execute_tool(tool_name, tool_args)
                    print(f"  📊 Result: {result}")
                    
                    # Add tool result
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(result)
                    })
            else:
                # No more tool calls, we have the final response
                final_response = assistant_message.content
                self.conversation_history.append({
                    "role": "assistant",
                    "content": final_response
                })
                return final_response
        
        return "I apologize, but I couldn't complete the calculation. Please try rephrasing your request."
    
    def reset(self):
        """Reset conversation history."""
        self.conversation_history = []


# =============================================================================
# 5. Interactive Demo
# =============================================================================

def run_interactive_demo():
    """Run an interactive calculator agent demo."""
    agent = CalculatorAgent()
    
    print("=" * 60)
    print("🧮 CALCULATOR AGENT")
    print("=" * 60)
    print("\nI can help you with:")
    print("  • Basic math (e.g., 'What's 15 * 23?')")
    print("  • Scientific calculations (e.g., 'Square root of 144')")
    print("  • Unit conversions (e.g., 'Convert 100 km to miles')")
    print("  • Percentages (e.g., 'What's 15% of 85?')")
    print("  • Tip calculations (e.g., 'Calculate 18% tip on $67.50')")
    print("\nType 'quit' to exit, 'reset' to clear history")
    print("-" * 60)
    
    while True:
        user_input = input("\n📝 You: ").strip()
        
        if user_input.lower() == 'quit':
            print("\nGoodbye! 👋")
            break
        elif user_input.lower() == 'reset':
            agent.reset()
            print("Conversation history cleared.")
            continue
        elif not user_input:
            continue
        
        print("\n🤖 Agent:")
        response = agent.chat(user_input)
        print(f"\n{response}")


# =============================================================================
# 6. Test Cases
# =============================================================================

def run_tool_tests():
    """
    Test all tools directly — no API key needed.
    
    This is the recommended first step when learning:
    verify tools work correctly before connecting an LLM.
    """
    print("=" * 60)
    print("CALCULATOR TOOLS - DIRECT TESTS (no API key needed)")
    print("=" * 60)
    
    # Basic calculation tests
    calc_tests = [
        # (expression, expected_result_or_error)
        ("15 + 27",          42),
        ("144 / 12",         12),
        ("(10 + 5) * 2",     30),
        ("10 / 0",           None),  # should error
        ("2 ** 1000",        None),  # DoS protection
        ("__import__('os')", None),  # injection blocked
    ]
    
    print("\nBasic Calculator:")
    for expr, expected in calc_tests:
        result = basic_calculate(expr)
        if result.success:
            actual = result.data["result"]
            ok = "✓" if expected is None or abs(actual - expected) < 0.001 else "✗"
            print(f"  {ok} {expr:25s} = {actual}")
        else:
            ok = "✓" if expected is None else "✗"
            print(f"  {ok} {expr:25s} → ERROR: {result.error}")
    
    # Conversion tests
    print("\nUnit Conversions:")
    conversions = [
        (100, "km", "mi"),   # 100 km to miles
        (98.6, "F", "C"),    # 98.6°F to °C
        (75, "kg", "lb"),    # 75 kg to pounds
    ]
    for val, from_u, to_u in conversions:
        result = convert_units(val, from_u, to_u)
        if result.success:
            print(f"  ✓ {val} {from_u} → {result.data['converted']}")
        else:
            print(f"  ✗ {val} {from_u} → {to_u}: {result.error}")
    
    # Percentage tests
    print("\nPercentage Calculations:")
    pct_tests = [
        (350, 20, "of"),          # 20% of 350
        (80, 15, "increase"),     # 80 + 15%
        (100, 10, "decrease"),    # 100 - 10%
    ]
    for val, pct, op in pct_tests:
        result = calculate_percentage(val, pct, op)
        if result.success:
            print(f"  ✓ {pct}% {op} {val} = {result.data['result']}")
    
    # Tip calculation test
    print("\nTip Calculator:")
    tip_result = calculate_tip(bill_amount=85.0, tip_percentage=18, split_ways=3)
    if tip_result.success:
        d = tip_result.data
        print(f"  Bill: ${d['bill']}, Tip: ${d['tip_amount']}, Total: ${d['total']}, Per person: ${d['per_person']}")


def run_tests():
    """Run test cases — tools directly + agent with API key if available."""
    run_tool_tests()
    
    if not _client:
        print("\n[Set OPENAI_API_KEY in .env to run agent integration tests]")
        return
    
    print("\n" + "=" * 60)
    print("CALCULATOR AGENT - INTEGRATION TESTS (requires API)")
    print("=" * 60)
    
    test_cases = [
        ("What is 15 + 27?",                          "basic arithmetic"),
        ("What's the square root of 256?",            "scientific calc"),
        ("Convert 100 kilometers to miles",            "unit conversion"),
        ("What is 20% of 350?",                        "percentage"),
        ("Calculate 18% tip on a $85 bill split 3 ways", "tip calculation"),
    ]
    
    agent = CalculatorAgent()
    for query, description in test_cases:
        print(f"\nTest: {description}")
        print(f"  Query: {query}")
        response = agent.chat(query)
        print(f"  Response: {response[:200]}")
        agent.reset()


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        run_tests()
    else:
        run_interactive_demo()
