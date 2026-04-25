"""
Module 6 - Coding Challenge Solution: ReAct Agent
=================================================

Complete solution for implementing a ReAct (Reasoning + Acting) agent from scratch.

Challenge Requirements:
1. Parse thought/action/observation format
2. Execute tools dynamically
3. Loop until final answer
4. Handle errors gracefully
5. Support max iterations
"""

import os
import json
import re
from typing import Dict, List, Any, Optional, Callable, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
try:
    from openai import OpenAI
    from dotenv import load_dotenv
    load_dotenv()
    _client = OpenAI(api_key=os.getenv("OPENAI_API_KEY")) if os.getenv("OPENAI_API_KEY") else None
except ImportError:
    _client = None

client = _client  # backward compat


# =============================================================================
# 1. Data Structures
# =============================================================================

class ActionType(Enum):
    TOOL_CALL = "tool_call"
    FINAL_ANSWER = "final_answer"
    INVALID = "invalid"


@dataclass
class ReActStep:
    """A single step in the ReAct loop."""
    iteration: int
    thought: str
    action_type: ActionType
    action: str
    action_input: Any
    observation: Optional[str] = None
    error: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> dict:
        return {
            "iteration": self.iteration,
            "thought": self.thought,
            "action_type": self.action_type.value,
            "action": self.action,
            "action_input": self.action_input,
            "observation": self.observation,
            "error": self.error,
            "timestamp": self.timestamp.isoformat()
        }


@dataclass
class ReActResult:
    """Final result from ReAct agent."""
    success: bool
    answer: Optional[str]
    trajectory: List[ReActStep]
    total_iterations: int
    total_time_ms: float
    error: Optional[str] = None
    
    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "answer": self.answer,
            "trajectory": [s.to_dict() for s in self.trajectory],
            "total_iterations": self.total_iterations,
            "total_time_ms": self.total_time_ms,
            "error": self.error
        }


@dataclass
class Tool:
    """Tool definition for ReAct agent."""
    name: str
    description: str
    function: Callable
    parameters: Dict[str, str]  # name -> description
    
    def get_description(self) -> str:
        """Get formatted tool description."""
        params = ", ".join([f"{k}: {v}" for k, v in self.parameters.items()])
        return f"{self.name}({params}) - {self.description}"


# =============================================================================
# 2. Response Parser
# =============================================================================

class ReActParser:
    """
    Parses LLM responses in ReAct format.
    
    Expected format:
    Thought: <reasoning>
    Action: <tool_name or Final Answer>
    Action Input: <input as JSON or text>
    """
    
    # Regex patterns for parsing
    THOUGHT_PATTERN = r"Thought:\s*(.+?)(?=Action:|$)"
    ACTION_PATTERN = r"Action:\s*(.+?)(?=Action Input:|$)"
    ACTION_INPUT_PATTERN = r"Action Input:\s*(.+?)(?=Thought:|Observation:|$)"
    
    @classmethod
    def parse(cls, response: str) -> Tuple[str, str, Any]:
        """
        Parse a ReAct response.
        
        Returns:
            Tuple of (thought, action, action_input)
        """
        # Clean up response
        response = response.strip()
        
        # Extract thought
        thought_match = re.search(cls.THOUGHT_PATTERN, response, re.DOTALL | re.IGNORECASE)
        thought = thought_match.group(1).strip() if thought_match else ""
        
        # Extract action
        action_match = re.search(cls.ACTION_PATTERN, response, re.DOTALL | re.IGNORECASE)
        action = action_match.group(1).strip() if action_match else ""
        
        # Extract action input
        input_match = re.search(cls.ACTION_INPUT_PATTERN, response, re.DOTALL | re.IGNORECASE)
        action_input_str = input_match.group(1).strip() if input_match else ""
        
        # Try to parse action input as JSON
        action_input = cls._parse_action_input(action_input_str)
        
        return thought, action, action_input
    
    @classmethod
    def _parse_action_input(cls, input_str: str) -> Any:
        """Parse action input, trying JSON first."""
        if not input_str:
            return {}
        
        # Try JSON parsing
        try:
            # Handle both raw JSON and JSON in code blocks
            if input_str.startswith("```"):
                # Extract from code block
                json_match = re.search(r"```(?:json)?\s*(.+?)\s*```", input_str, re.DOTALL)
                if json_match:
                    input_str = json_match.group(1)
            
            return json.loads(input_str)
        except json.JSONDecodeError:
            pass
        
        # Try key-value parsing
        if ":" in input_str and not input_str.startswith("http"):
            try:
                pairs = {}
                for line in input_str.split("\n"):
                    if ":" in line:
                        key, value = line.split(":", 1)
                        pairs[key.strip()] = value.strip().strip('"\'')
                if pairs:
                    return pairs
            except:
                pass
        
        # Return as string
        return input_str
    
    @classmethod
    def determine_action_type(cls, action: str) -> ActionType:
        """Determine the type of action."""
        action_lower = action.lower().strip()
        
        if action_lower in ["final answer", "final_answer", "finish", "done"]:
            return ActionType.FINAL_ANSWER
        elif action_lower and not action_lower.startswith("none"):
            return ActionType.TOOL_CALL
        else:
            return ActionType.INVALID


# =============================================================================
# 3. ReAct Agent
# =============================================================================

class ReActAgent:
    """
    ReAct (Reasoning + Acting) Agent Implementation.
    
    The agent follows this loop:
    1. Receive query
    2. Think about what to do
    3. Choose an action (tool or final answer)
    4. Execute action and observe result
    5. Repeat until final answer or max iterations
    """
    
    SYSTEM_PROMPT = """You are a helpful AI assistant that solves problems step by step using available tools.

You have access to the following tools:
{tools}

For EVERY response, you MUST use this EXACT format:

Thought: [Your reasoning about what to do next. Think step by step.]
Action: [The tool name to use, OR "Final Answer" if you have the answer]
Action Input: [The input for the tool as JSON, OR your final answer text]

Important rules:
1. ALWAYS include Thought, Action, and Action Input
2. Use tools to gather information before answering
3. When you have enough information, use "Final Answer" as the action
4. Be precise with tool inputs - use correct parameter names
5. If a tool fails, try a different approach

Begin!"""

    def __init__(
        self,
        tools: List[Tool],
        model: str = "gpt-4-turbo-preview",
        max_iterations: int = 10,
        verbose: bool = True
    ):
        self.tools = {tool.name: tool for tool in tools}
        self.model = model
        self.max_iterations = max_iterations
        self.verbose = verbose
        self.parser = ReActParser()
    
    def run(self, query: str) -> ReActResult:
        """
        Run the ReAct loop on a query.
        
        Args:
            query: The user's question or task
            
        Returns:
            ReActResult with answer and trajectory
        """
        import time
        start_time = time.time()
        
        # Build system prompt with tools
        tools_desc = "\n".join([tool.get_description() for tool in self.tools.values()])
        system_prompt = self.SYSTEM_PROMPT.format(tools=tools_desc)
        
        # Initialize conversation
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Question: {query}"}
        ]
        
        trajectory: List[ReActStep] = []
        
        for i in range(self.max_iterations):
            if self.verbose:
                print(f"\n{'='*50}")
                print(f"Iteration {i + 1}")
                print('='*50)
            
            # Get LLM response
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0.7,
                    max_tokens=1000
                )
                assistant_message = response.choices[0].message.content
            except Exception as e:
                return ReActResult(
                    success=False,
                    answer=None,
                    trajectory=trajectory,
                    total_iterations=i + 1,
                    total_time_ms=(time.time() - start_time) * 1000,
                    error=f"LLM error: {str(e)}"
                )
            
            if self.verbose:
                print(f"\nLLM Response:\n{assistant_message}")
            
            # Parse response
            thought, action, action_input = self.parser.parse(assistant_message)
            action_type = self.parser.determine_action_type(action)
            
            step = ReActStep(
                iteration=i + 1,
                thought=thought,
                action_type=action_type,
                action=action,
                action_input=action_input
            )
            
            # Check for final answer
            if action_type == ActionType.FINAL_ANSWER:
                step.observation = "Task completed"
                trajectory.append(step)
                
                # Extract final answer
                answer = action_input if isinstance(action_input, str) else json.dumps(action_input)
                
                if self.verbose:
                    print(f"\n✅ Final Answer: {answer}")
                
                return ReActResult(
                    success=True,
                    answer=answer,
                    trajectory=trajectory,
                    total_iterations=i + 1,
                    total_time_ms=(time.time() - start_time) * 1000
                )
            
            # Execute tool
            if action_type == ActionType.TOOL_CALL:
                observation = self._execute_tool(action, action_input)
                step.observation = observation
                
                if self.verbose:
                    print(f"\nObservation: {observation}")
            else:
                step.error = "Invalid action format"
                step.observation = "Error: Could not parse action. Please use the correct format."
            
            trajectory.append(step)
            
            # Add to conversation
            messages.append({"role": "assistant", "content": assistant_message})
            messages.append({"role": "user", "content": f"Observation: {step.observation}"})
        
        # Max iterations reached
        return ReActResult(
            success=False,
            answer=None,
            trajectory=trajectory,
            total_iterations=self.max_iterations,
            total_time_ms=(time.time() - start_time) * 1000,
            error="Max iterations reached without finding answer"
        )
    
    def _execute_tool(self, tool_name: str, tool_input: Any) -> str:
        """Execute a tool and return observation."""
        # Normalize tool name
        tool_name = tool_name.strip().lower().replace(" ", "_")
        
        # Find matching tool
        matched_tool = None
        for name, tool in self.tools.items():
            if name.lower() == tool_name:
                matched_tool = tool
                break
        
        if not matched_tool:
            return f"Error: Tool '{tool_name}' not found. Available tools: {list(self.tools.keys())}"
        
        # Prepare arguments
        if isinstance(tool_input, dict):
            kwargs = tool_input
        elif isinstance(tool_input, str):
            # Try to use string as first positional argument
            params = list(matched_tool.parameters.keys())
            if params:
                kwargs = {params[0]: tool_input}
            else:
                kwargs = {}
        else:
            kwargs = {}
        
        # Execute
        try:
            result = matched_tool.function(**kwargs)
            
            # Format result
            if isinstance(result, (dict, list)):
                return json.dumps(result, indent=2)
            return str(result)
            
        except TypeError as e:
            return f"Error: Invalid arguments for {tool_name}. {str(e)}"
        except Exception as e:
            return f"Error executing {tool_name}: {str(e)}"


# =============================================================================
# 4. Example Tools
# =============================================================================

def search_web(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    """Search the web for information."""
    # Mock implementation
    return [
        {"title": f"Result {i+1}: {query}", "snippet": f"Information about {query}...", "url": f"https://example.com/{i}"}
        for i in range(min(max_results, 3))
    ]


def calculate(expression: str) -> float:
    """Evaluate a mathematical expression."""
    # Safe evaluation
    allowed = set("0123456789+-*/().^ ")
    if not all(c in allowed for c in expression):
        raise ValueError("Invalid characters in expression")
    expression = expression.replace("^", "**")
    return eval(expression)


def get_current_date() -> str:
    """Get the current date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def lookup_fact(topic: str) -> str:
    """Look up a fact about a topic."""
    # Mock knowledge base
    facts = {
        "python": "Python is a high-level programming language created by Guido van Rossum in 1991.",
        "ai": "Artificial Intelligence (AI) is the simulation of human intelligence by machines.",
        "react": "ReAct is a prompting paradigm that combines reasoning and acting in language models.",
    }
    topic_lower = topic.lower()
    for key, fact in facts.items():
        if key in topic_lower:
            return fact
    return f"No specific fact found for '{topic}'. Try a web search."


# Create tool definitions
EXAMPLE_TOOLS = [
    Tool(
        name="search_web",
        description="Search the web for information on any topic",
        function=search_web,
        parameters={"query": "search query", "max_results": "maximum results (default 5)"}
    ),
    Tool(
        name="calculate",
        description="Perform mathematical calculations",
        function=calculate,
        parameters={"expression": "mathematical expression to evaluate"}
    ),
    Tool(
        name="get_current_date",
        description="Get the current date and time",
        function=get_current_date,
        parameters={}
    ),
    Tool(
        name="lookup_fact",
        description="Look up a fact from the knowledge base",
        function=lookup_fact,
        parameters={"topic": "topic to look up"}
    ),
]


# =============================================================================
# 5. Demo
# =============================================================================

def main():
    print("=" * 60)
    print("REACT AGENT SOLUTION")
    print("=" * 60)
    
    # Create agent
    agent = ReActAgent(
        tools=EXAMPLE_TOOLS,
        max_iterations=5,
        verbose=True
    )
    
    # Show available tools
    print("\n📌 AVAILABLE TOOLS:")
    print("-" * 40)
    for tool in EXAMPLE_TOOLS:
        print(f"  • {tool.get_description()}")
    
    # Demo queries
    demo_queries = [
        "What is 25 * 4 + 10?",
        "What is the current date?",
        "Tell me about Python programming language",
    ]
    
    print("\n📌 DEMO EXECUTION:")
    print("-" * 40)
    
    # Run first query as demo
    query = demo_queries[0]
    print(f"\n🔍 Query: {query}")
    
    # Note: Actual execution requires OpenAI API key
    print("""
    
    [Demo would run here with API key]
    
    Expected trajectory:
    
    Iteration 1:
    Thought: I need to calculate 25 * 4 + 10
    Action: calculate
    Action Input: {"expression": "25 * 4 + 10"}
    Observation: 110
    
    Iteration 2:
    Thought: I have the answer from the calculation
    Action: Final Answer
    Action Input: The result of 25 * 4 + 10 is 110
    """)
    
    # Show parser demo
    print("\n📌 PARSER DEMO:")
    print("-" * 40)
    
    sample_response = """Thought: I need to search for information about AI agents.
Action: search_web
Action Input: {"query": "AI agents overview", "max_results": 3}"""
    
    thought, action, action_input = ReActParser.parse(sample_response)
    action_type = ReActParser.determine_action_type(action)
    
    print(f"Input:\n{sample_response}\n")
    print(f"Parsed:")
    print(f"  Thought: {thought}")
    print(f"  Action: {action}")
    print(f"  Action Input: {action_input}")
    print(f"  Action Type: {action_type.value}")


if __name__ == "__main__":
    main()
