"""
Module 2.6: ReAct Agent Implementation
======================================

A complete ReAct (Reasoning + Acting) agent implementation from scratch.
This is the most common agentic pattern used in production systems.
"""

import os
import json
import re
from dataclasses import dataclass, field
from typing import Optional, Any
from datetime import datetime
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# =============================================================================
# 1. Data Structures
# =============================================================================

@dataclass
class AgentAction:
    """Represents an action the agent decides to take."""
    tool: str
    tool_input: dict
    reasoning: str


@dataclass
class AgentObservation:
    """Represents the result of an action."""
    tool: str
    result: Any
    error: Optional[str] = None


@dataclass
class AgentStep:
    """A single step in the agent's reasoning process."""
    thought: str
    action: Optional[AgentAction] = None
    observation: Optional[AgentObservation] = None
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class AgentResponse:
    """Final response from the agent."""
    output: str
    steps: list[AgentStep]
    total_tokens: int = 0
    success: bool = True


# =============================================================================
# 2. Tool Definitions
# =============================================================================

def search_knowledge_base(query: str) -> dict:
    """Search internal knowledge base."""
    # Simulated knowledge base
    knowledge = {
        "python": "Python is a high-level programming language known for readability.",
        "react": "React is a JavaScript library for building user interfaces.",
        "agent": "An AI agent is an autonomous system that can reason and take actions.",
        "llm": "Large Language Models are neural networks trained on text data.",
    }
    
    results = []
    query_lower = query.lower()
    for key, value in knowledge.items():
        if key in query_lower or query_lower in key:
            results.append({"topic": key, "content": value})
    
    return {"query": query, "results": results, "count": len(results)}


def calculate(expression: str) -> dict:
    """Perform mathematical calculations."""
    try:
        allowed = set("0123456789+-*/.() ")
        if not all(c in allowed for c in expression):
            return {"error": "Invalid characters in expression"}
        result = eval(expression)
        return {"expression": expression, "result": round(result, 6)}
    except Exception as e:
        return {"error": str(e)}


def get_weather(location: str) -> dict:
    """Get weather for a location (simulated)."""
    weather_data = {
        "new york": {"temp": 22, "condition": "Sunny", "humidity": 45},
        "london": {"temp": 15, "condition": "Rainy", "humidity": 80},
        "tokyo": {"temp": 28, "condition": "Cloudy", "humidity": 65},
    }
    
    data = weather_data.get(location.lower())
    if data:
        return {"location": location, **data}
    return {"error": f"Weather data not available for {location}"}


def write_file(filename: str, content: str) -> dict:
    """Write content to a file (simulated)."""
    # In production, this would actually write to disk
    return {"status": "success", "filename": filename, "bytes_written": len(content)}


# Tool registry
TOOLS = {
    "search_knowledge_base": {
        "function": search_knowledge_base,
        "description": "Search the internal knowledge base for information on a topic.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"}
            },
            "required": ["query"]
        }
    },
    "calculate": {
        "function": calculate,
        "description": "Perform mathematical calculations. Use for any math operations.",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "Math expression to evaluate"}
            },
            "required": ["expression"]
        }
    },
    "get_weather": {
        "function": get_weather,
        "description": "Get current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "City name"}
            },
            "required": ["location"]
        }
    },
    "write_file": {
        "function": write_file,
        "description": "Write content to a file.",
        "parameters": {
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the file"},
                "content": {"type": "string", "description": "Content to write"}
            },
            "required": ["filename", "content"]
        }
    }
}


# =============================================================================
# 3. ReAct Prompt Template
# =============================================================================

REACT_SYSTEM_PROMPT = """You are a helpful AI assistant that solves problems step by step.

You have access to the following tools:
{tool_descriptions}

To use a tool, respond with:
Thought: [Your reasoning about what to do next]
Action: [tool_name]
Action Input: {{"param1": "value1", "param2": "value2"}}

After receiving an observation, continue reasoning:
Thought: [Your analysis of the observation]
Action: [next tool or "Final Answer"]
Action Input: [tool input or final response]

When you have enough information to answer, respond with:
Thought: [Final reasoning]
Action: Final Answer
Action Input: [Your complete answer to the user]

Rules:
1. Always start with a Thought
2. Use tools to gather information - don't make up facts
3. Be concise but thorough
4. If a tool returns an error, try a different approach
5. Provide the Final Answer when you have enough information

Current date: {current_date}
"""


def get_tool_descriptions() -> str:
    """Generate tool descriptions for the prompt."""
    descriptions = []
    for name, tool in TOOLS.items():
        params = json.dumps(tool["parameters"]["properties"], indent=2)
        descriptions.append(f"- {name}: {tool['description']}\n  Parameters: {params}")
    return "\n".join(descriptions)


# =============================================================================
# 4. ReAct Agent Class
# =============================================================================

class ReActAgent:
    """
    ReAct Agent that combines reasoning and acting.
    
    The agent follows a Thought → Action → Observation loop until
    it has enough information to provide a final answer.
    """
    
    def __init__(
        self,
        model: str = "gpt-4-turbo-preview",
        max_iterations: int = 10,
        verbose: bool = True
    ):
        self.model = model
        self.max_iterations = max_iterations
        self.verbose = verbose
        self.steps: list[AgentStep] = []
    
    def _build_system_prompt(self) -> str:
        """Build the system prompt with tool descriptions."""
        return REACT_SYSTEM_PROMPT.format(
            tool_descriptions=get_tool_descriptions(),
            current_date=datetime.now().strftime("%Y-%m-%d")
        )
    
    def _parse_response(self, response: str) -> tuple[str, Optional[str], Optional[dict]]:
        """
        Parse the LLM response to extract thought, action, and action input.
        
        Returns: (thought, action, action_input)
        """
        thought = ""
        action = None
        action_input = None
        
        # Extract Thought
        thought_match = re.search(r'Thought:\s*(.+?)(?=Action:|$)', response, re.DOTALL)
        if thought_match:
            thought = thought_match.group(1).strip()
        
        # Extract Action
        action_match = re.search(r'Action:\s*(.+?)(?=Action Input:|$)', response, re.DOTALL)
        if action_match:
            action = action_match.group(1).strip()
        
        # Extract Action Input
        input_match = re.search(r'Action Input:\s*(.+?)$', response, re.DOTALL)
        if input_match:
            input_str = input_match.group(1).strip()
            
            # Try to parse as JSON
            try:
                # Handle both JSON objects and plain strings
                if input_str.startswith('{'):
                    action_input = json.loads(input_str)
                else:
                    action_input = {"input": input_str}
            except json.JSONDecodeError:
                action_input = {"input": input_str}
        
        return thought, action, action_input
    
    def _execute_tool(self, tool_name: str, tool_input: dict) -> AgentObservation:
        """Execute a tool and return the observation."""
        if tool_name not in TOOLS:
            return AgentObservation(
                tool=tool_name,
                result=None,
                error=f"Unknown tool: {tool_name}"
            )
        
        try:
            result = TOOLS[tool_name]["function"](**tool_input)
            return AgentObservation(tool=tool_name, result=result)
        except Exception as e:
            return AgentObservation(tool=tool_name, result=None, error=str(e))
    
    def _format_scratchpad(self) -> str:
        """Format the agent's previous steps as a scratchpad."""
        scratchpad = []
        
        for step in self.steps:
            scratchpad.append(f"Thought: {step.thought}")
            
            if step.action:
                scratchpad.append(f"Action: {step.action.tool}")
                scratchpad.append(f"Action Input: {json.dumps(step.action.tool_input)}")
            
            if step.observation:
                if step.observation.error:
                    scratchpad.append(f"Observation: Error - {step.observation.error}")
                else:
                    scratchpad.append(f"Observation: {json.dumps(step.observation.result)}")
        
        return "\n".join(scratchpad)
    
    def run(self, user_input: str) -> AgentResponse:
        """
        Run the agent on a user input.
        
        Returns an AgentResponse with the final output and all steps taken.
        """
        self.steps = []
        total_tokens = 0
        
        if self.verbose:
            print("\n" + "=" * 60)
            print(f"🤖 ReAct Agent Processing: {user_input}")
            print("=" * 60)
        
        for iteration in range(self.max_iterations):
            if self.verbose:
                print(f"\n--- Iteration {iteration + 1} ---")
            
            # Build messages
            messages = [
                {"role": "system", "content": self._build_system_prompt()},
                {"role": "user", "content": user_input}
            ]
            
            # Add scratchpad if we have previous steps
            scratchpad = self._format_scratchpad()
            if scratchpad:
                messages.append({"role": "assistant", "content": scratchpad})
                messages.append({"role": "user", "content": "Continue."})
            
            # Get LLM response
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.3,
                max_tokens=1000
            )
            
            total_tokens += response.usage.total_tokens
            llm_output = response.choices[0].message.content
            
            if self.verbose:
                print(f"\n📝 LLM Output:\n{llm_output}")
            
            # Parse response
            thought, action, action_input = self._parse_response(llm_output)
            
            # Create step
            step = AgentStep(thought=thought)
            
            # Check for final answer
            if action and action.lower() == "final answer":
                final_answer = action_input.get("input", str(action_input)) if action_input else thought
                
                if self.verbose:
                    print(f"\n✅ Final Answer: {final_answer}")
                
                self.steps.append(step)
                return AgentResponse(
                    output=final_answer,
                    steps=self.steps,
                    total_tokens=total_tokens
                )
            
            # Execute tool if action specified
            if action and action_input:
                step.action = AgentAction(
                    tool=action,
                    tool_input=action_input,
                    reasoning=thought
                )
                
                if self.verbose:
                    print(f"\n🔧 Executing: {action}({action_input})")
                
                observation = self._execute_tool(action, action_input)
                step.observation = observation
                
                if self.verbose:
                    if observation.error:
                        print(f"❌ Error: {observation.error}")
                    else:
                        print(f"📊 Result: {observation.result}")
            
            self.steps.append(step)
        
        # Max iterations reached
        return AgentResponse(
            output="I apologize, but I couldn't complete the task within the allowed iterations.",
            steps=self.steps,
            total_tokens=total_tokens,
            success=False
        )


# =============================================================================
# 5. Demonstration
# =============================================================================

def main():
    """Demonstrate the ReAct agent."""
    
    agent = ReActAgent(verbose=True)
    
    # Test queries
    test_queries = [
        "What is the weather in Tokyo and how does it compare to London?",
        "Calculate 25% of 340 and tell me about Python programming.",
        "What is 15 * 23 + 7?",
    ]
    
    print("\n" + "=" * 70)
    print("ReAct AGENT DEMONSTRATION")
    print("=" * 70)
    
    # Run first query as demo
    query = test_queries[0]
    
    # Uncomment to run with API:
    # response = agent.run(query)
    # print(f"\n📋 Summary:")
    # print(f"   Output: {response.output}")
    # print(f"   Steps: {len(response.steps)}")
    # print(f"   Tokens: {response.total_tokens}")
    
    print("\n[Uncomment the agent.run() call and add your API key to run]")
    
    # Show what the agent would do
    print("\n📝 Example Query:", query)
    print("\n🔄 Expected Flow:")
    print("   1. Thought: Need to get weather for both cities")
    print("   2. Action: get_weather({location: 'Tokyo'})")
    print("   3. Observation: {temp: 28, condition: 'Cloudy'}")
    print("   4. Thought: Got Tokyo, now need London")
    print("   5. Action: get_weather({location: 'London'})")
    print("   6. Observation: {temp: 15, condition: 'Rainy'}")
    print("   7. Thought: Have both, can compare")
    print("   8. Action: Final Answer")
    print("   9. Output: Comparison of weather in both cities")


if __name__ == "__main__":
    main()
