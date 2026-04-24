"""
Module 1.5: First Agent Project - Calculator Agent
==================================================

Build your first complete AI agent from scratch!
This agent can perform calculations, unit conversions, and financial computations.
"""

import os
import json
import math
from typing import Any
from dataclasses import dataclass
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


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
    Perform basic arithmetic calculations.
    Supports: +, -, *, /, parentheses
    """
    try:
        allowed_chars = set("0123456789+-*/.() ")
        if not all(c in allowed_chars for c in expression):
            return ToolResult(False, None, "Invalid characters in expression")
        
        result = eval(expression)
        return ToolResult(True, {"expression": expression, "result": round(result, 6)})
    except ZeroDivisionError:
        return ToolResult(False, None, "Division by zero")
    except Exception as e:
        return ToolResult(False, None, f"Calculation error: {str(e)}")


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

def run_tests():
    """Run test cases for the calculator agent."""
    
    print("=" * 60)
    print("CALCULATOR AGENT - TEST CASES")
    print("=" * 60)
    
    test_cases = [
        # Basic arithmetic
        ("What is 15 + 27?", "basic arithmetic"),
        ("Calculate 144 / 12", "division"),
        
        # Scientific
        ("What's the square root of 256?", "square root"),
        ("What is 2 to the power of 10?", "power"),
        
        # Conversions
        ("Convert 100 kilometers to miles", "unit conversion"),
        ("What is 98.6 Fahrenheit in Celsius?", "temperature conversion"),
        
        # Percentages
        ("What is 20% of 350?", "percentage of"),
        ("Increase 80 by 15%", "percentage increase"),
        
        # Tip calculation
        ("Calculate 18% tip on a $85 bill split 3 ways", "tip calculation"),
    ]
    
    # Note: Uncomment to run with API
    # agent = CalculatorAgent()
    # for query, description in test_cases:
    #     print(f"\n📝 Test: {description}")
    #     print(f"   Query: {query}")
    #     response = agent.chat(query)
    #     print(f"   Response: {response}")
    #     agent.reset()
    
    print("\n[Tests require API key - uncomment code to run]")


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        run_tests()
    else:
        run_interactive_demo()
