"""
Module 1.1: Introduction to AI Agents - Code Examples
=====================================================

This file demonstrates the fundamental difference between
traditional programming and agentic approaches.
"""

import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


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
        print(f"\n📝 User Input: {user_input}")
        print("-" * 50)
        
        # Traditional approach
        print("\n1️⃣ Traditional (Rule-Based):")
        print(f"   {traditional_assistant(user_input)}")
        
        # LLM approach (uncomment to run - requires API key)
        # print("\n2️⃣ LLM-Powered:")
        # print(f"   {llm_assistant(user_input)}")
        
        # Agentic approach (uncomment to run - requires API key)
        # print("\n3️⃣ Agentic (Reasoning + Action):")
        # print(agentic_assistant(user_input))
        
        print("\n" + "=" * 70)


# =============================================================================
# Key Concepts Illustrated
# =============================================================================

"""
KEY DIFFERENCES:

1. TRADITIONAL APPROACH
   - Pros: Fast, predictable, no API costs
   - Cons: Limited flexibility, requires anticipating all inputs
   
2. LLM APPROACH
   - Pros: Understands natural language, flexible responses
   - Cons: No access to real-time data, can't take actions
   
3. AGENTIC APPROACH
   - Pros: Can reason, plan, and take actions; highly flexible
   - Cons: More complex, higher latency, requires careful design

The agentic approach adds:
- REASONING: The agent thinks through the problem
- PLANNING: The agent creates a plan of action
- TOOL USE: The agent can call external functions
- ITERATION: The agent can refine its approach based on results
"""


if __name__ == "__main__":
    demonstrate_approaches()
