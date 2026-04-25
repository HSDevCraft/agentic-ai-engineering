"""
Module 1.1: Introduction to AI Agents - Code Examples
=====================================================

Demonstrates the fundamental difference between:
  1. Traditional rule-based systems
  2. LLM-powered responses
  3. Agentic reasoning + action

Runs without API key (Examples 1, 4, 5).
Set OPENAI_API_KEY in .env for full demos.
"""

import os
import re
from datetime import datetime
from typing import Optional, Dict, Any

try:
    from openai import OpenAI
    from dotenv import load_dotenv
    load_dotenv()
    _client = OpenAI(api_key=os.getenv("OPENAI_API_KEY")) if os.getenv("OPENAI_API_KEY") else None
except ImportError:
    _client = None
    print("Note: 'openai' not installed. LLM demos will be skipped.")

# Alias for backward compatibility
client = _client


# =============================================================================
# Example 1: Traditional Approach - Rule-Based Response
# =============================================================================

def traditional_assistant(user_input: str) -> str:
    """
    Traditional rule-based approach with hardcoded responses.
    Limited flexibility, requires anticipating all possible inputs.
    """
    user_input_lower = user_input.lower()
    
    if "weather" in user_input_lower:
        return "I can't actually check the weather. Try a weather app!"
    elif "time" in user_input_lower:
        from datetime import datetime
        return f"The current time is {datetime.now().strftime('%H:%M:%S')}"
    elif "hello" in user_input_lower or "hi" in user_input_lower:
        return "Hello! How can I help you today?"
    else:
        return "I don't understand that request."


# =============================================================================
# Example 2: LLM-Powered Approach - More Flexible
# =============================================================================

def llm_assistant(user_input: str) -> str:
    """
    LLM-powered approach - understands natural language but still limited
    to what's in its training data.
    """
    response = client.chat.completions.create(
        model="gpt-4-turbo-preview",
        messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant. Answer questions concisely."
            },
            {
                "role": "user",
                "content": user_input
            }
        ],
        temperature=0.7,
        max_tokens=500
    )
    return response.choices[0].message.content


# =============================================================================
# Example 3: Agentic Approach - Reasoning + Action
# =============================================================================

def agentic_assistant(user_input: str) -> str:
    """
    Agentic approach - the LLM reasons about what to do and can take actions.
    This is a simplified example showing the core concept.
    """
    
    # Available tools the agent can use
    available_tools = """
    Available Tools:
    1. get_current_time() - Returns the current date and time
    2. calculate(expression) - Evaluates a mathematical expression
    3. search_web(query) - Searches the web for information
    4. respond(message) - Sends a final response to the user
    """
    
    # Agent's reasoning prompt
    system_prompt = f"""You are an intelligent agent that can reason and take actions.

{available_tools}

When given a user request:
1. THINK: Analyze what the user needs
2. PLAN: Decide which tools to use and in what order
3. ACT: Specify the tool calls needed
4. RESPOND: Formulate the final response

Format your response as:
THOUGHT: [Your reasoning about the request]
PLAN: [Your plan to address it]
ACTION: [Tool to call, e.g., get_current_time() or calculate("2+2")]
RESPONSE: [Final response to user, or "PENDING" if more actions needed]
"""
    
    response = client.chat.completions.create(
        model="gpt-4-turbo-preview",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input}
        ],
        temperature=0.3,
        max_tokens=1000
    )
    
    return response.choices[0].message.content


# =============================================================================
# Demonstration
# =============================================================================

# =============================================================================
# Example 4: Simulated Agent (runs without API key)
# Shows the full agent loop pattern using mock LLM
# =============================================================================

class MockLLM:
    """
    Mock LLM for demos without API key.
    Returns scripted responses to show the agent loop concept.
    """
    def __init__(self):
        self._step = 0
        self._scripts: Dict[str, list] = {
            "time": [
                {"thought": "User wants the time", "action": "get_current_time", "args": {}},
                {"finish": True}
            ],
            "calculate": [
                {"thought": "Calculate tip: 15% of $47.50", "action": "calculate",
                 "args": {"expression": "47.50 * 0.15"}},
                {"finish": True}
            ],
        }
    
    def decide(self, query: str, context: list) -> dict:
        """Return scripted action for demo."""
        if "time" in query.lower():
            script = self._scripts["time"]
        elif "tip" in query.lower() or "percent" in query.lower() or "%" in query:
            script = self._scripts["calculate"]
        else:
            return {"finish": True, "response": "I understand your question. Let me help you with that."}
        
        step = self._step
        self._step += 1
        return script[min(step, len(script) - 1)]


# Simple tool implementations for the mock demo
def _tool_get_current_time() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def _tool_calculate(expression: str) -> str:
    """Safe calculator using AST."""
    import ast
    import operator as op
    SAFE = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv}
    def _eval(n):
        if isinstance(n, ast.Constant): return n.value
        elif isinstance(n, ast.BinOp) and type(n.op) in SAFE:
            return SAFE[type(n.op)](_eval(n.left), _eval(n.right))
        raise ValueError("Unsafe")
    result = _eval(ast.parse(expression, mode='eval').body)
    return f"{round(result, 2)}"

_TOOLS = {
    "get_current_time": _tool_get_current_time,
    "calculate": _tool_calculate,
}


def simulated_agent(user_input: str) -> str:
    """
    Demonstrates the agent loop concept without an API key.
    Uses a scripted mock LLM to show: Think → Act → Observe → Respond.
    """
    llm = MockLLM()
    context = []
    
    print(f"  Query: {user_input}")
    
    for step in range(5):
        decision = llm.decide(user_input, context)
        
        if decision.get("finish"):
            # Generate response from context
            if context:
                last_obs = context[-1].get("observation", "")
                return f"Answer: {last_obs}"
            return decision.get("response", "Done")
        
        action = decision.get("action")
        args = decision.get("args", {})
        
        print(f"  [Step {step+1}] Thought: {decision.get('thought', '')}")
        print(f"            Action: {action}({args})")
        
        # Execute tool
        if action in _TOOLS:
            try:
                result = _TOOLS[action](**args)
                print(f"            Result: {result}")
                context.append({"action": action, "observation": result})
            except Exception as e:
                print(f"            Error: {e}")
                context.append({"action": action, "observation": f"Error: {e}"})
    
    return "Couldn't complete"


# =============================================================================
# Example 5: Agent Comparison Table (no API needed)
# =============================================================================

COMPARISON_TABLE = {
    "Feature": ["Traditional", "LLM", "Agent"],
    "Natural Language": ["No", "Yes", "Yes"],
    "Can Take Actions": ["No", "No", "Yes"],
    "Reasoning": ["None", "Basic", "Multi-step"],
    "Uses Tools": ["No", "No", "Yes"],
    "Handles Unknown Input": ["No", "Yes", "Yes"],
    "Cost per Request": ["$0", "~$0.001", "~$0.01"],
    "Latency": ["< 1ms", "~1s", "2-10s"],
}

def show_comparison_table():
    """Print comparison table for the three approaches."""
    print("\nApproach Comparison:")
    print(f"{'Feature':<30} {'Traditional':>15} {'LLM':>10} {'Agent':>10}")
    print("-" * 67)
    for feature, values in COMPARISON_TABLE.items():
        if feature == "Feature":
            continue
        print(f"{feature:<30} {values[0]:>15} {values[1]:>10} {values[2]:>10}")


def demonstrate_approaches():
    """Compare the three approaches with the same input."""
    
    test_inputs = [
        "What time is it?",
        "Can you help me plan a trip to Paris?",
        "What's 15% tip on a $47.50 bill?"
    ]
    
    print("=" * 70)
    print("COMPARING TRADITIONAL vs LLM vs AGENTIC APPROACHES")
    print("=" * 70)
    
    for user_input in test_inputs:
        print(f"\nUser Input: '{user_input}'")
        print("-" * 50)
        
        # 1. Traditional (always runs)
        print("\n[1] Traditional (Rule-Based):")
        print(f"    {traditional_assistant(user_input)}")
        
        # 2. LLM (requires API key)
        if _client:
            print("\n[2] LLM-Powered:")
            print(f"    {llm_assistant(user_input)}")
        else:
            print("\n[2] LLM-Powered: [Set OPENAI_API_KEY to run]")
        
        # 3. Agentic (requires API key for full version, simulated shows concept)
        if _client:
            print("\n[3] Agentic (Full, with API):")
            result = agentic_assistant(user_input)
            print(f"    {result[:300]}")
        else:
            print("\n[3] Agentic (Simulated, no API needed):")
            result = simulated_agent(user_input)
            print(f"    {result}")
    
    # Always show comparison table
    show_comparison_table()


if __name__ == "__main__":
    demonstrate_approaches()
