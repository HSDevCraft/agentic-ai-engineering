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
    """Safely evaluate a mathematical expression."""
    try:
        # Only allow safe mathematical operations
        allowed_chars = set("0123456789+-*/.() ")
        if not all(c in allowed_chars for c in expression):
            return {"error": "Invalid characters in expression"}
        
        result = eval(expression)
        return {"expression": expression, "result": result}
    except Exception as e:
        return {"error": str(e)}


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
# 3. Tool Registry (Maps function names to actual functions)
# =============================================================================

TOOL_REGISTRY: dict[str, Callable] = {
    "get_current_weather": get_current_weather,
    "calculate": calculate,
    "search_database": search_database,
}


def execute_tool(tool_name: str, tool_args: dict) -> Any:
    """Execute a tool by name with given arguments."""
    if tool_name not in TOOL_REGISTRY:
        return {"error": f"Unknown tool: {tool_name}"}
    
    try:
        return TOOL_REGISTRY[tool_name](**tool_args)
    except Exception as e:
        return {"error": f"Tool execution failed: {str(e)}"}


# =============================================================================
# 4. Agent with Tool Use (The Complete Loop)
# =============================================================================

class ToolUsingAgent:
    """An agent that can use tools to answer questions."""
    
    def __init__(self, model: str = "gpt-4-turbo-preview"):
        self.model = model
        self.system_prompt = """You are a helpful assistant with access to tools.

Use the available tools when needed to answer user questions accurately.
Always prefer using tools over making up information.

When you receive tool results, use them to formulate your final response."""
    
    def run(self, user_message: str, max_iterations: int = 5) -> str:
        """Run the agent with the given user message."""
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_message}
        ]
        
        for iteration in range(max_iterations):
            print(f"\n--- Iteration {iteration + 1} ---")
            
            # Call the LLM
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto"  # Let the model decide
            )
            
            assistant_message = response.choices[0].message
            
            # Check if the model wants to call tools
            if assistant_message.tool_calls:
                # Add assistant's message with tool calls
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
                
                # Execute each tool call
                for tool_call in assistant_message.tool_calls:
                    tool_name = tool_call.function.name
                    tool_args = json.loads(tool_call.function.arguments)
                    
                    print(f"🔧 Calling tool: {tool_name}")
                    print(f"   Arguments: {tool_args}")
                    
                    # Execute the tool
                    result = execute_tool(tool_name, tool_args)
                    print(f"   Result: {result}")
                    
                    # Add tool result to messages
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(result)
                    })
            else:
                # No tool calls, return the response
                print("✅ Final response generated")
                return assistant_message.content
        
        return "Max iterations reached without a final response."


# =============================================================================
# 5. Parallel Tool Calling
# =============================================================================

def parallel_tool_example():
    """Demonstrate parallel tool calling with multiple queries."""
    
    agent = ToolUsingAgent()
    
    # This query should trigger multiple tool calls
    query = "What's the weather in New York and London, and what's 15% of 85?"
    
    print("=" * 60)
    print("PARALLEL TOOL CALLING EXAMPLE")
    print("=" * 60)
    print(f"\nUser Query: {query}")
    
    # The agent will likely call all three tools in parallel
    response = agent.run(query)
    print(f"\nFinal Response:\n{response}")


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
    print("OPENAI FUNCTION CALLING DEMONSTRATION")
    print("=" * 70)
    
    # Test individual tools
    print("\n📍 Testing Individual Tools:")
    print("-" * 40)
    
    print("\n1. Weather Tool:")
    print(get_current_weather("New York", "celsius"))
    
    print("\n2. Calculator Tool:")
    print(calculate("15 * 0.18"))
    
    print("\n3. Search Tool:")
    print(search_database("AI agents", limit=2))
    
    # Test the full agent (requires API key)
    print("\n" + "=" * 70)
    print("FULL AGENT TEST")
    print("=" * 70)
    
    # Uncomment to run with API:
    # agent = ToolUsingAgent()
    # response = agent.run("What's the weather in Tokyo?")
    # print(f"\nResponse: {response}")
    
    print("\n[Uncomment the agent test code and add your API key to run]")


if __name__ == "__main__":
    main()
