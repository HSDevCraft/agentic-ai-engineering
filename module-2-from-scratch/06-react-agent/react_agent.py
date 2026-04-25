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
    """
    Perform mathematical calculations using AST (never eval()).
    
    SECURITY NOTE: Using eval() with user/LLM-provided expressions is
    a critical vulnerability. This implementation uses Python's AST parser
    with a strict whitelist of allowed operations.
    """
    import ast
    import operator as op
    
    SAFE_OPS = {
        ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul,
        ast.Div: op.truediv, ast.Mod: op.mod, ast.Pow: op.pow,
        ast.UAdd: op.pos, ast.USub: op.neg, ast.FloorDiv: op.floordiv,
    }
    
    def _safe_eval(node):
        if isinstance(node, ast.Constant):
            return node.value
        elif isinstance(node, ast.BinOp):
            if type(node.op) not in SAFE_OPS:
                raise ValueError(f"Operation not allowed: {type(node.op).__name__}")
            l, r = _safe_eval(node.left), _safe_eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(r) > 100:
                raise ValueError("Exponent too large")
            return SAFE_OPS[type(node.op)](l, r)
        elif isinstance(node, ast.UnaryOp):
            if type(node.op) not in SAFE_OPS:
                raise ValueError(f"Unary op not allowed")
            return SAFE_OPS[type(node.op)](_safe_eval(node.operand))
        else:
            raise ValueError(f"Disallowed expression type: {type(node).__name__}")
    
    try:
        if len(expression) > 200:
            return {"error": "Expression too long"}
        result = _safe_eval(ast.parse(expression, mode='eval').body)
        return {"expression": expression, "result": round(float(result), 10)}
    except ZeroDivisionError:
        return {"error": "Division by zero"}
    except (ValueError, SyntaxError) as e:
        return {"error": f"Invalid expression: {e}"}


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
    Production ReAct Agent with:
    - Loop detection (prevents same action repeated)
    - Scratchpad compression (prevents context overflow)
    - Cost tracking per run
    - Configurable verbosity
    """
    
    def __init__(
        self,
        model: str = "gpt-4o-mini",
        max_iterations: int = 10,
        verbose: bool = True,
        max_scratchpad_chars: int = 6000  # Compress scratchpad above this
    ):
        self.model = model
        self.max_iterations = max_iterations
        self.verbose = verbose
        self.max_scratchpad_chars = max_scratchpad_chars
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
        """
        Format previous steps as a scratchpad for the next LLM call.
        
        Compression: If scratchpad exceeds max_scratchpad_chars, keep only
        the last 3 steps verbatim and summarise earlier ones.
        This prevents context overflow in long-running agents.
        """
        lines = []
        for step in self.steps:
            lines.append(f"Thought: {step.thought}")
            if step.action:
                lines.append(f"Action: {step.action.tool}")
                lines.append(f"Action Input: {json.dumps(step.action.tool_input)}")
            if step.observation:
                obs = (f"Error - {step.observation.error}" if step.observation.error
                       else json.dumps(step.observation.result))
                # Truncate long observations (tool returning huge results)
                if len(obs) > 500:
                    obs = obs[:500] + "...[truncated]"
                lines.append(f"Observation: {obs}")
        
        full = "\n".join(lines)
        
        # Compress if too long
        if len(full) > self.max_scratchpad_chars:
            # Keep last 3 steps verbatim
            recent_steps = self.steps[-3:]
            recent_lines = []
            for step in recent_steps:
                recent_lines.append(f"Thought: {step.thought}")
                if step.action:
                    recent_lines.append(f"Action: {step.action.tool}")
                    recent_lines.append(f"Action Input: {json.dumps(step.action.tool_input)}")
                if step.observation:
                    obs = (f"Error - {step.observation.error}" if step.observation.error
                           else str(step.observation.result)[:300])
                    recent_lines.append(f"Observation: {obs}")
            
            summary = f"[Earlier steps summary: Searched {len(self.steps)-3} times, "\
                      f"used tools: {list(set(s.action.tool for s in self.steps[:-3] if s.action))}]"
            return summary + "\n" + "\n".join(recent_lines)
        
        return full
    
    def _detect_loop(self) -> bool:
        """
        Detect if the agent is repeating the same action.
        Returns True if a loop is detected (last 3 actions are identical).
        """
        if len(self.steps) < 3:
            return False
        
        last_3 = [s.action for s in self.steps[-3:] if s.action]
        if len(last_3) < 3:
            return False
        
        # Check if all 3 actions are the same tool with same args
        return (
            last_3[0].tool == last_3[1].tool == last_3[2].tool and
            last_3[0].tool_input == last_3[1].tool_input
        )
    
    def run(self, user_input: str) -> AgentResponse:
        """
        Run the ReAct agent loop.
        
        Returns AgentResponse with final output and all reasoning steps.
        Safety features: max_iterations, loop detection, scratchpad compression.
        """
        self.steps = []
        total_tokens = 0
        
        if self.verbose:
            print(f"\nReAct Agent | Query: {user_input[:80]}")
            print("-" * 60)
        
        for iteration in range(self.max_iterations):
            
            # SAFETY: Loop detection — stop if repeating same action 3× in a row
            if self._detect_loop():
                loop_msg = ("Loop detected: same action repeated 3 times. "
                            "Please try rephrasing your question.")
                if self.verbose:
                    print(f"\n[LOOP DETECTED] Stopping agent.")
                return AgentResponse(
                    output=loop_msg,
                    steps=self.steps,
                    total_tokens=total_tokens,
                    success=False
                )
            
            # Build messages (scratchpad may be compressed for long runs)
            messages = [
                {"role": "system", "content": self._build_system_prompt()},
                {"role": "user", "content": user_input}
            ]
            
            scratchpad = self._format_scratchpad()
            if scratchpad:
                messages.append({"role": "assistant", "content": scratchpad})
                messages.append({"role": "user", "content": "Continue reasoning."})
            
            # LLM call with stop sequences to keep output clean
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.1,    # Low temp for reliable format adherence
                max_tokens=800,     # Enough for reasoning + action
                stop=["Observation:"]  # Stop before generating fake observations
            )
            
            total_tokens += response.usage.total_tokens
            llm_output = response.choices[0].message.content or ""
            
            if self.verbose:
                print(f"\n[Step {iteration+1}]\n{llm_output.strip()}")
            
            thought, action, action_input = self._parse_response(llm_output)
            step = AgentStep(thought=thought)
            
            # Done: final answer
            if action and action.lower() in ("final answer", "final_answer"):
                final_answer = (
                    action_input.get("input", str(action_input))
                    if action_input else thought
                )
                self.steps.append(step)
                if self.verbose:
                    print(f"\nFinal Answer: {final_answer}")
                return AgentResponse(
                    output=final_answer,
                    steps=self.steps,
                    total_tokens=total_tokens,
                    success=True
                )
            
            # Execute tool
            if action and action_input is not None:
                step.action = AgentAction(
                    tool=action,
                    tool_input=action_input,
                    reasoning=thought
                )
                
                if self.verbose:
                    args_str = json.dumps(action_input, separators=(',', ':'))[:80]
                    print(f"  --> Tool: {action}({args_str})")
                
                observation = self._execute_tool(action, action_input)
                step.observation = observation
                
                if self.verbose:
                    obs_str = observation.error or str(observation.result)[:100]
                    status = "ERROR" if observation.error else "OK"
                    print(f"  [{status}] {obs_str}")
            else:
                # No action parsed — model may be confused
                # Inject a reminder about the format
                step.observation = AgentObservation(
                    tool="system",
                    result="No action detected. Remember to use the format: Thought/Action/Action Input",
                )
            
            self.steps.append(step)
        
        return AgentResponse(
            output=f"Could not complete task in {self.max_iterations} iterations.",
            steps=self.steps,
            total_tokens=total_tokens,
            success=False
        )


# =============================================================================
# 5. Demonstration
# =============================================================================

# =============================================================================
# 5. Tool-Only Mode (Production Alternative to Text-Based ReAct)
# =============================================================================

class FunctionCallingAgent:
    """
    Modern alternative to text-based ReAct using native function calling.
    
    WHY THIS IS BETTER IN PRODUCTION:
    - Native function calling is more reliable (no string parsing)
    - Parallel tool calls (call weather + calculate simultaneously)
    - Model is fine-tuned for this format
    - No format errors, no scratchpad management
    
    WHEN TO USE TEXT-BASED REACT INSTEAD:
    - Models without native function calling support
    - Fine-tuning: text format is easier to create training data for
    - Educational purposes (visible reasoning traces)
    """
    
    def __init__(self, model: str = "gpt-4o-mini", max_iterations: int = 10):
        self.model = model
        self.max_iterations = max_iterations
        self.system_prompt = """You are a helpful assistant. Use tools when needed.
        Think step by step. Use parallel tool calls when information is independent."""
    
    def run(self, user_input: str) -> AgentResponse:
        """Run using native function calling API."""
        
        # Convert TOOLS dict to OpenAI format
        openai_tools = [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": spec["description"],
                    "parameters": spec["parameters"]
                }
            }
            for name, spec in TOOLS.items()
        ]
        
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_input}
        ]
        
        steps = []
        total_tokens = 0
        
        for _ in range(self.max_iterations):
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=openai_tools,
                tool_choice="auto"
            )
            
            msg = response.choices[0].message
            total_tokens += response.usage.total_tokens
            
            if not msg.tool_calls:  # Done
                return AgentResponse(
                    output=msg.content or "",
                    steps=steps,
                    total_tokens=total_tokens,
                    success=True
                )
            
            messages.append(msg.model_dump(exclude_none=False))
            
            for tc in msg.tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    args = {}
                
                result = TOOLS[name]["function"](**args) if name in TOOLS else {"error": "Unknown tool"}
                
                step = AgentStep(
                    thought=f"Called {name}",
                    action=AgentAction(tool=name, tool_input=args, reasoning=""),
                    observation=AgentObservation(tool=name, result=result)
                )
                steps.append(step)
                
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(result)
                })
        
        return AgentResponse(
            output="Max iterations reached",
            steps=steps,
            total_tokens=total_tokens,
            success=False
        )


# =============================================================================
# 6. Demonstrations
# =============================================================================

def demo_tool_logic():
    """Demo 1: Test tools locally without API key."""
    print("=" * 60)
    print("DEMO 1: Tool Logic (no API key needed)")
    print("=" * 60)
    
    print("\nCalculator tests:")
    for expr, label in [
        ("15 * 23 + 7",   "Basic arithmetic"),
        ("(10 + 5) / 3",  "Division"),
        ("2 ** 1000",      "Large exponent — blocked"),
        ("__import__",     "Injection — blocked"),
    ]:
        result = calculate(expr)
        print(f"  {label:30s}: {result}")
    
    print("\nWeather tool:")
    for city in ["Tokyo", "London", "Paris"]:
        print(f"  {city}: {get_weather(city)}")


def main():
    print("=" * 60)
    print("ReAct AGENT — PRODUCTION IMPLEMENTATION")
    print("=" * 60)
    
    # Always run tool logic demo (no API needed)
    demo_tool_logic()
    
    if not os.getenv("OPENAI_API_KEY"):
        print("\n[Set OPENAI_API_KEY to run agent demos]")
        return
    
    # Demo: Text-based ReAct
    print("\n" + "=" * 60)
    print("DEMO 2: Text-Based ReAct Agent")
    print("=" * 60)
    react_agent = ReActAgent(model="gpt-4o-mini", verbose=True)
    result = react_agent.run("What is the weather in Tokyo and what is 25% of the temperature in Fahrenheit?")
    print(f"\nResult: {result.output}")
    print(f"Steps: {len(result.steps)}, Tokens: {result.total_tokens}")
    
    # Demo: Function calling (faster, more reliable)
    print("\n" + "=" * 60)
    print("DEMO 3: Function Calling Agent (production recommended)")
    print("=" * 60)
    fc_agent = FunctionCallingAgent(model="gpt-4o-mini")
    result = fc_agent.run("Compare weather in Tokyo and London, then calculate 15% of their average temperature.")
    print(f"\nResult: {result.output}")
    print(f"Steps: {len(result.steps)}, Tokens: {result.total_tokens}")


if __name__ == "__main__":
    main()
