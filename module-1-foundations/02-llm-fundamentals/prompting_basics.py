"""
Module 1.2: LLM Fundamentals - Prompting Basics
================================================

This file demonstrates effective prompting strategies for agentic AI systems.
"""

import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# =============================================================================
# 1. Basic Prompting Patterns
# =============================================================================

def basic_prompt(user_query: str) -> str:
    """Simple prompt without structure - often produces inconsistent results."""
    response = client.chat.completions.create(
        model="gpt-4-turbo-preview",
        messages=[
            {"role": "user", "content": user_query}
        ],
        temperature=0.7
    )
    return response.choices[0].message.content


def structured_prompt(user_query: str) -> str:
    """Structured prompt with clear instructions - more reliable for agents."""
    system_prompt = """You are a helpful AI assistant. 

When responding to queries:
1. First, identify what the user is asking for
2. Consider if you need any clarification
3. Provide a clear, concise response
4. If uncertain, acknowledge your limitations

Always be factual and avoid speculation."""

    response = client.chat.completions.create(
        model="gpt-4-turbo-preview",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_query}
        ],
        temperature=0.5
    )
    return response.choices[0].message.content


# =============================================================================
# 2. Role-Based Prompting for Agents
# =============================================================================

def create_agent_system_prompt(
    role: str,
    capabilities: list[str],
    constraints: list[str],
    output_format: str
) -> str:
    """Create a structured system prompt for an agent."""
    
    capabilities_str = "\n".join(f"- {cap}" for cap in capabilities)
    constraints_str = "\n".join(f"- {con}" for con in constraints)
    
    return f"""# Role
You are {role}.

# Capabilities
{capabilities_str}

# Constraints
{constraints_str}

# Output Format
{output_format}
"""


# Example: Research Agent System Prompt
RESEARCH_AGENT_PROMPT = create_agent_system_prompt(
    role="a research assistant specializing in gathering and synthesizing information",
    capabilities=[
        "Search for information on various topics",
        "Summarize complex documents",
        "Compare and contrast different sources",
        "Identify key facts and insights",
        "Cite sources appropriately"
    ],
    constraints=[
        "Never fabricate information or sources",
        "Always indicate confidence level in findings",
        "Acknowledge when information might be outdated",
        "Ask for clarification if the research scope is unclear"
    ],
    output_format="""Structure your responses as:
## Summary
[Brief overview of findings]

## Key Points
- [Point 1]
- [Point 2]
- [Point 3]

## Sources
[List of sources used]

## Confidence Level
[High/Medium/Low with explanation]"""
)


# =============================================================================
# 3. Few-Shot Prompting for Consistent Tool Use
# =============================================================================

FEW_SHOT_TOOL_PROMPT = """You are an AI agent that can use tools to help users.

Available Tools:
- calculator(expression): Evaluates mathematical expressions
- search(query): Searches the web for information
- get_weather(location): Gets current weather for a location

Given a user request, determine which tool to use and format your response.

## Examples

User: What's 25% of 340?
Thought: This is a math calculation, I should use the calculator.
Action: calculator("0.25 * 340")
Result: 85
Response: 25% of 340 is 85.

User: What's the weather like in Tokyo?
Thought: User wants weather information for a specific location.
Action: get_weather("Tokyo")
Result: Sunny, 22°C
Response: The weather in Tokyo is currently sunny with a temperature of 22°C.

User: Who won the 2024 Super Bowl?
Thought: This requires current information, I need to search.
Action: search("2024 Super Bowl winner")
Result: The Kansas City Chiefs won Super Bowl LVIII
Response: The Kansas City Chiefs won the 2024 Super Bowl (Super Bowl LVIII).

## Now handle this request:
"""


def few_shot_agent(user_query: str) -> str:
    """Agent using few-shot prompting for consistent tool use."""
    response = client.chat.completions.create(
        model="gpt-4-turbo-preview",
        messages=[
            {"role": "system", "content": FEW_SHOT_TOOL_PROMPT},
            {"role": "user", "content": user_query}
        ],
        temperature=0.3  # Lower temperature for more consistent tool selection
    )
    return response.choices[0].message.content


# =============================================================================
# 4. Chain-of-Thought Prompting
# =============================================================================

COT_PROMPT = """You are a problem-solving AI assistant.

When given a complex problem:
1. Break it down into smaller steps
2. Think through each step explicitly
3. Show your reasoning process
4. Arrive at a conclusion

Always use the format:
Step 1: [First step of reasoning]
Step 2: [Second step of reasoning]
...
Conclusion: [Final answer]
"""


def chain_of_thought(problem: str) -> str:
    """Use chain-of-thought prompting for complex reasoning."""
    response = client.chat.completions.create(
        model="gpt-4-turbo-preview",
        messages=[
            {"role": "system", "content": COT_PROMPT},
            {"role": "user", "content": problem}
        ],
        temperature=0.5
    )
    return response.choices[0].message.content


# =============================================================================
# 5. Output Formatting with JSON
# =============================================================================

JSON_OUTPUT_PROMPT = """You are an AI assistant that always responds in valid JSON format.

Your response must follow this schema:
{
    "intent": "string - what the user is trying to accomplish",
    "entities": ["list of key entities mentioned"],
    "sentiment": "positive|negative|neutral",
    "requires_action": boolean,
    "suggested_action": "string or null"
}

Respond ONLY with valid JSON, no other text."""


def structured_json_output(user_input: str) -> dict:
    """Get structured JSON output from the LLM."""
    import json
    
    response = client.chat.completions.create(
        model="gpt-4-turbo-preview",
        messages=[
            {"role": "system", "content": JSON_OUTPUT_PROMPT},
            {"role": "user", "content": user_input}
        ],
        temperature=0.3,
        response_format={"type": "json_object"}  # Enforce JSON output
    )
    
    return json.loads(response.choices[0].message.content)


# =============================================================================
# 6. Temperature Comparison
# =============================================================================

def compare_temperatures(prompt: str, temperatures: list[float] = [0.0, 0.5, 1.0]):
    """Compare outputs at different temperature settings."""
    results = {}
    
    for temp in temperatures:
        response = client.chat.completions.create(
            model="gpt-4-turbo-preview",
            messages=[{"role": "user", "content": prompt}],
            temperature=temp,
            max_tokens=200
        )
        results[temp] = response.choices[0].message.content
    
    return results


# =============================================================================
# Demonstration
# =============================================================================

def main():
    print("=" * 70)
    print("PROMPTING STRATEGIES DEMONSTRATION")
    print("=" * 70)
    
    # Example 1: Research Agent Prompt
    print("\n📝 Research Agent System Prompt:")
    print("-" * 50)
    print(RESEARCH_AGENT_PROMPT)
    
    # Example 2: Few-Shot Tool Selection
    print("\n🔧 Few-Shot Tool Selection Example:")
    print("-" * 50)
    print("Query: 'Calculate the tip on a $85 dinner at 18%'")
    # Uncomment to run with API:
    # print(few_shot_agent("Calculate the tip on a $85 dinner at 18%"))
    
    # Example 3: Chain of Thought
    print("\n🧠 Chain-of-Thought Example:")
    print("-" * 50)
    problem = "If a train travels at 60 mph for 2.5 hours, then at 80 mph for 1.5 hours, what's the total distance?"
    print(f"Problem: {problem}")
    # Uncomment to run with API:
    # print(chain_of_thought(problem))
    
    # Example 4: JSON Output
    print("\n📋 Structured JSON Output Example:")
    print("-" * 50)
    user_input = "I want to book a flight to New York next week"
    print(f"Input: {user_input}")
    # Uncomment to run with API:
    # print(structured_json_output(user_input))


if __name__ == "__main__":
    main()
