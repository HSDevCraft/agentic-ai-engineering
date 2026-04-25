"""
Module 1.2: LLM Fundamentals - Prompting Basics
================================================

Demonstrates effective prompting strategies for agentic AI systems:
  - Zero-shot, few-shot, chain-of-thought prompting
  - Role-based system prompts
  - Structured output (JSON mode)
  - Token counting and cost estimation

LocalDemos (no API key needed):
  - Token estimation
  - Prompt template builder
  - Cost calculator
  - Prompt quality analyzer

Set OPENAI_API_KEY in .env for full LLM demos.
"""

import os
import re
import json
from typing import Dict, List, Optional, Any

try:
    from openai import OpenAI
    from dotenv import load_dotenv
    load_dotenv()
    _client = OpenAI(api_key=os.getenv("OPENAI_API_KEY")) if os.getenv("OPENAI_API_KEY") else None
except ImportError:
    _client = None

client = _client  # backward compat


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
    if _client:
        print(structured_json_output(user_input))
    else:
        print("[Set OPENAI_API_KEY to run]")


# =============================================================================
# 7. Local Demos — No API Key Needed
# =============================================================================

def estimate_tokens(text: str) -> int:
    """
    Rough token estimate for cost planning.
    Rule: ~4 characters per token for English text.
    For exact counts, use tiktoken library.
    """
    return max(1, len(text) // 4)


def estimate_cost(
    system_prompt: str,
    user_message: str,
    expected_output_words: int = 200,
    model: str = "gpt-4o-mini"
) -> dict:
    """
    Estimate cost before making an API call.
    Use this to catch accidental large prompts early.
    """
    PRICING = {
        "gpt-4o":       {"input": 0.005, "output": 0.015},
        "gpt-4o-mini":  {"input": 0.00015, "output": 0.0006},
        "gpt-4-turbo":  {"input": 0.01, "output": 0.03},
    }
    
    # Estimate token counts
    input_tokens = estimate_tokens(system_prompt + user_message) + 50  # overhead
    output_tokens = expected_output_words * 1.3  # words to tokens ratio
    
    p = PRICING.get(model, {"input": 0.001, "output": 0.002})
    cost = (input_tokens * p["input"] + output_tokens * p["output"]) / 1000
    
    return {
        "model": model,
        "input_tokens_est": int(input_tokens),
        "output_tokens_est": int(output_tokens),
        "total_tokens_est": int(input_tokens + output_tokens),
        "cost_usd_est": f"${cost:.6f}",
        "cost_per_1000_requests": f"${cost * 1000:.3f}"
    }


def analyze_prompt_quality(prompt: str) -> dict:
    """
    Analyze a prompt for common quality issues.
    No API key needed — purely static analysis.
    """
    issues = []
    suggestions = []
    score = 100
    
    # Check: Does it have a clear role definition?
    if not any(word in prompt.lower() for word in ["you are", "act as", "your role", "your job"]):
        issues.append("No role definition")
        suggestions.append("Add 'You are a [role]...' at the start")
        score -= 15
    
    # Check: Does it specify output format?
    format_words = ["json", "list", "bullet", "format", "respond with", "output"]
    if not any(word in prompt.lower() for word in format_words):
        issues.append("No output format specified")
        suggestions.append("Specify format: 'Respond in JSON', 'Use bullet points', etc.")
        score -= 10
    
    # Check: Is it too short (likely vague)?
    if len(prompt.split()) < 20:
        issues.append("Prompt is very short (likely too vague)")
        suggestions.append("Add more context and specific instructions")
        score -= 20
    
    # Check: Does it have constraints?
    constraint_words = ["do not", "don't", "never", "always", "must", "should", "only"]
    if not any(word in prompt.lower() for word in constraint_words):
        suggestions.append("Consider adding constraints (e.g., 'Always cite sources')")
    
    # Check: Does it handle edge cases?
    if "if" not in prompt.lower() and "when" not in prompt.lower():
        suggestions.append("Consider adding edge case handling (e.g., 'If unsure, say...')")
    
    return {
        "score": max(0, score),
        "grade": "A" if score >= 90 else "B" if score >= 75 else "C" if score >= 60 else "D",
        "issues": issues,
        "suggestions": suggestions,
        "word_count": len(prompt.split()),
        "token_estimate": estimate_tokens(prompt)
    }


def build_agent_prompt(
    role: str,
    goal: str,
    tools: List[str],
    constraints: List[str],
    output_format: str = "plain text"
) -> str:
    """
    Build a well-structured agent system prompt from components.
    
    This template ensures all key sections are present:
    role, goal, tools, constraints, output format.
    """
    tools_section = "\n".join(f"- {t}" for t in tools)
    constraints_section = "\n".join(f"- {c}" for c in constraints)
    
    return f"""You are a {role}.

Your goal: {goal}

Available tools:
{tools_section}

Constraints:
{constraints_section}

Output format: {output_format}

When responding:
1. Think through the problem step by step
2. Use tools when you need current or specific information
3. Be concise but complete
4. If you cannot complete the task, explain why"""


def demo_local_utilities():
    """Demonstrations that run without any API key."""
    print("\n" + "=" * 60)
    print("LOCAL UTILITIES (no API key needed)")
    print("=" * 60)
    
    # 1. Token estimation
    print("\n1. Token Estimation:")
    texts = [
        "Hello world",
        "You are a helpful AI assistant...",
        "A" * 500,
    ]
    for text in texts:
        print(f"  {repr(text[:40]):45s}: ~{estimate_tokens(text)} tokens")
    
    # 2. Cost estimation
    print("\n2. Cost Estimation:")
    system_prompt = "You are a helpful assistant that answers questions."
    user_msg = "Explain quantum computing in simple terms."
    for model in ["gpt-4o-mini", "gpt-4o"]:
        est = estimate_cost(system_prompt, user_msg, model=model)
        print(f"  {model:20s}: {est['cost_usd_est']:10s} ({est['input_tokens_est']} in + {est['output_tokens_est']} out tokens)")
    
    # 3. Prompt quality analysis
    print("\n3. Prompt Quality Analysis:")
    prompts = [
        ("Bad prompt", "Help me"),
        ("OK prompt", "You are a helpful assistant. Answer the user's questions."),
        ("Good prompt", RESEARCH_AGENT_PROMPT[:200]),
    ]
    for name, prompt in prompts:
        analysis = analyze_prompt_quality(prompt)
        print(f"\n  {name}:")
        print(f"    Score: {analysis['score']}/100 (Grade: {analysis['grade']})")
        if analysis["issues"]:
            print(f"    Issues: {analysis['issues']}")
        if analysis["suggestions"]:
            print(f"    Suggestions: {analysis['suggestions'][:2]}")
    
    # 4. Prompt builder
    print("\n4. Prompt Builder:")
    prompt = build_agent_prompt(
        role="Research Analyst",
        goal="Find and summarise relevant information to answer user questions",
        tools=["web_search(query)", "get_document(url)", "calculate(expression)"],
        constraints=["Only cite verified sources", "Never make up facts"],
        output_format="structured report with citations"
    )
    print(f"  Generated prompt ({len(prompt.split())} words, ~{estimate_tokens(prompt)} tokens):")
    print(f"  {prompt[:200]}...")
    quality = analyze_prompt_quality(prompt)
    print(f"  Quality score: {quality['score']}/100 (Grade: {quality['grade']})")


if __name__ == "__main__":
    # Local demos always run
    demo_local_utilities()
    
    # API demos run if key is set
    if _client:
        main()
    else:
        print("\n[Set OPENAI_API_KEY in .env to run LLM-powered demos]")
