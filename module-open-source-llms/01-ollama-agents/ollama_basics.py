"""
Module: Open Source LLMs - Ollama Basics
==========================================

Run powerful LLMs completely locally using Ollama.
Zero API costs, full privacy, offline capable.

Prerequisites:
    1. Install Ollama: https://ollama.ai
    2. Pull a model: ollama pull llama3.2
    3. pip install ollama langchain-ollama
"""

import json
import time
from typing import List, Dict, Any, Optional, Generator
from dataclasses import dataclass, field
from enum import Enum

try:
    import ollama
    from langchain_ollama import ChatOllama
    from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False
    print("Install: pip install ollama langchain-ollama")


# =============================================================================
# 1. Available Models & Their Strengths
# =============================================================================

RECOMMENDED_MODELS = {
    # General purpose agents
    "llama3.2": {
        "size": "3B",
        "best_for": ["quick tasks", "simple reasoning", "low RAM"],
        "context": "128K",
        "pull_cmd": "ollama pull llama3.2"
    },
    "llama3.1:8b": {
        "size": "8B",
        "best_for": ["general agents", "tool use", "instruction following"],
        "context": "128K",
        "pull_cmd": "ollama pull llama3.1:8b"
    },
    "qwen2.5:14b": {
        "size": "14B",
        "best_for": ["complex reasoning", "math", "coding", "analysis"],
        "context": "128K",
        "pull_cmd": "ollama pull qwen2.5:14b"
    },
    "mistral:7b": {
        "size": "7B",
        "best_for": ["function calling", "structured output", "JSON"],
        "context": "32K",
        "pull_cmd": "ollama pull mistral:7b"
    },
    "phi3:mini": {
        "size": "3.8B",
        "best_for": ["fast inference", "limited hardware", "simple tasks"],
        "context": "128K",
        "pull_cmd": "ollama pull phi3:mini"
    },
    "codellama:7b": {
        "size": "7B",
        "best_for": ["code generation", "debugging", "code explanation"],
        "context": "16K",
        "pull_cmd": "ollama pull codellama:7b"
    },
    "deepseek-r1:8b": {
        "size": "8B",
        "best_for": ["reasoning", "step-by-step thinking", "complex problems"],
        "context": "64K",
        "pull_cmd": "ollama pull deepseek-r1:8b"
    },
}


# =============================================================================
# 2. Ollama Client Wrapper
# =============================================================================

@dataclass
class OllamaResponse:
    """Structured response from Ollama."""
    content: str
    model: str
    total_duration_ms: float
    load_duration_ms: float
    prompt_eval_count: int
    eval_count: int
    tokens_per_second: float = 0.0


class OllamaClient:
    """
    Wrapper around the Ollama Python SDK.
    
    Provides:
    - Simple chat interface
    - Streaming support
    - JSON mode for structured output
    - Model management
    """
    
    def __init__(self, host: str = "http://localhost:11434"):
        if not OLLAMA_AVAILABLE:
            raise ImportError("Install ollama: pip install ollama")
        self.host = host
        self.client = ollama.Client(host=host)
    
    def list_models(self) -> List[str]:
        """List all locally available models."""
        try:
            models = self.client.list()
            return [m['name'] for m in models.get('models', [])]
        except Exception as e:
            return []
    
    def pull_model(self, model: str, verbose: bool = True) -> bool:
        """Pull a model from Ollama registry."""
        try:
            if verbose:
                print(f"Pulling {model}...")
            self.client.pull(model)
            if verbose:
                print(f"✅ {model} ready")
            return True
        except Exception as e:
            print(f"❌ Failed to pull {model}: {e}")
            return False
    
    def chat(
        self,
        messages: List[Dict[str, str]],
        model: str = "llama3.2",
        temperature: float = 0.7,
        max_tokens: int = 2048,
        json_mode: bool = False,
        system_prompt: Optional[str] = None
    ) -> OllamaResponse:
        """Send a chat request to Ollama."""
        
        # Prepend system message if provided
        if system_prompt:
            messages = [{"role": "system", "content": system_prompt}] + messages
        
        options = {
            "temperature": temperature,
            "num_predict": max_tokens,
        }
        
        if json_mode:
            options["format"] = "json"
        
        start_time = time.time()
        
        response = self.client.chat(
            model=model,
            messages=messages,
            options=options,
            format="json" if json_mode else None
        )
        
        # Parse metrics
        total_ns = response.get('total_duration', 0)
        load_ns = response.get('load_duration', 0)
        prompt_tokens = response.get('prompt_eval_count', 0)
        output_tokens = response.get('eval_count', 0)
        
        tps = 0
        if total_ns > 0:
            tps = output_tokens / (total_ns / 1e9)
        
        return OllamaResponse(
            content=response['message']['content'],
            model=model,
            total_duration_ms=total_ns / 1e6,
            load_duration_ms=load_ns / 1e6,
            prompt_eval_count=prompt_tokens,
            eval_count=output_tokens,
            tokens_per_second=tps
        )
    
    def stream_chat(
        self,
        messages: List[Dict[str, str]],
        model: str = "llama3.2",
        temperature: float = 0.7,
        system_prompt: Optional[str] = None
    ) -> Generator[str, None, None]:
        """Stream a chat response token by token."""
        if system_prompt:
            messages = [{"role": "system", "content": system_prompt}] + messages
        
        stream = self.client.chat(
            model=model,
            messages=messages,
            options={"temperature": temperature},
            stream=True
        )
        
        for chunk in stream:
            if chunk.get('message', {}).get('content'):
                yield chunk['message']['content']
    
    def generate_structured(
        self,
        prompt: str,
        schema: Dict[str, Any],
        model: str = "llama3.2"
    ) -> Dict[str, Any]:
        """Generate structured JSON output matching a schema."""
        system = f"""You are a helpful assistant that ALWAYS responds in valid JSON.
Your response must match this exact schema:
{json.dumps(schema, indent=2)}

Respond ONLY with the JSON object, no other text."""
        
        response = self.chat(
            messages=[{"role": "user", "content": prompt}],
            model=model,
            system_prompt=system,
            json_mode=True
        )
        
        try:
            return json.loads(response.content)
        except json.JSONDecodeError:
            # Try to extract JSON from response
            import re
            json_match = re.search(r'\{.*\}', response.content, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            return {}


# =============================================================================
# 3. Ollama-Powered Agent
# =============================================================================

@dataclass
class AgentTool:
    """Tool definition for the local agent."""
    name: str
    description: str
    parameters: Dict[str, str]
    function: Any  # Callable


class LocalOllamaAgent:
    """
    A fully local AI agent powered by Ollama.
    
    No API keys required. Runs completely offline.
    Supports tool calling via structured JSON output.
    """
    
    SYSTEM_PROMPT = """You are a helpful AI assistant running locally on the user's machine.

You have access to the following tools:
{tools}

To use a tool, respond ONLY with this JSON format:
{{
    "thought": "your reasoning about what to do",
    "action": "tool_name",
    "input": {{"param": "value"}}
}}

When you have the final answer, respond with:
{{
    "thought": "I now have enough information to answer",
    "action": "final_answer",
    "input": {{"answer": "your complete answer here"}}
}}

IMPORTANT: Always respond with valid JSON only."""

    def __init__(
        self,
        tools: List[AgentTool],
        model: str = "llama3.1:8b",
        max_iterations: int = 8
    ):
        self.tools = {t.name: t for t in tools}
        self.model = model
        self.max_iterations = max_iterations
        self.client = OllamaClient()
        self.history: List[Dict] = []
    
    def run(self, query: str) -> str:
        """Run the agent on a query."""
        # Build tools description
        tools_desc = "\n".join([
            f"- {t.name}({', '.join(f'{k}: {v}' for k, v in t.parameters.items())}): {t.description}"
            for t in self.tools.values()
        ])
        
        system = self.SYSTEM_PROMPT.format(tools=tools_desc)
        messages = [{"role": "user", "content": f"Task: {query}"}]
        
        print(f"\n🤖 Local Agent ({self.model}) running...")
        print(f"📝 Task: {query}\n")
        
        for i in range(self.max_iterations):
            # Get agent response
            response = self.client.chat(
                messages=messages,
                model=self.model,
                system_prompt=system,
                json_mode=True,
                temperature=0.3  # Lower temp for more reliable JSON
            )
            
            messages.append({"role": "assistant", "content": response.content})
            
            # Parse response
            try:
                action_data = json.loads(response.content)
            except json.JSONDecodeError:
                # Try to fix malformed JSON
                import re
                fixed = re.search(r'\{.*\}', response.content, re.DOTALL)
                if fixed:
                    action_data = json.loads(fixed.group())
                else:
                    observation = "Error: Could not parse your response as JSON. Please respond with valid JSON."
                    messages.append({"role": "user", "content": f"Observation: {observation}"})
                    continue
            
            thought = action_data.get("thought", "")
            action = action_data.get("action", "")
            action_input = action_data.get("input", {})
            
            print(f"  [{i+1}] 💭 {thought[:80]}...")
            print(f"       🔧 Action: {action}")
            
            # Check for final answer
            if action in ["final_answer", "finish", "done"]:
                answer = action_input.get("answer", str(action_input))
                print(f"\n✅ Answer: {answer}")
                print(f"   ⏱️  {response.total_duration_ms:.0f}ms | {response.tokens_per_second:.1f} tok/s")
                return answer
            
            # Execute tool
            observation = self._execute_tool(action, action_input)
            print(f"       👁️  {str(observation)[:80]}...")
            
            messages.append({
                "role": "user",
                "content": f"Observation: {json.dumps(observation) if isinstance(observation, dict) else str(observation)}"
            })
        
        return "Max iterations reached without finding answer."
    
    def _execute_tool(self, tool_name: str, tool_input: Dict) -> Any:
        """Execute a tool."""
        tool_name = tool_name.strip().lower()
        
        # Find tool
        tool = None
        for name, t in self.tools.items():
            if name.lower() == tool_name:
                tool = t
                break
        
        if not tool:
            return f"Error: Tool '{tool_name}' not found. Available: {list(self.tools.keys())}"
        
        try:
            return tool.function(**tool_input)
        except TypeError as e:
            return f"Error: Invalid arguments. {e}"
        except Exception as e:
            return f"Tool error: {e}"


# =============================================================================
# 4. LangChain + Ollama Integration
# =============================================================================

class LangChainOllamaAgent:
    """Agent using LangChain's ChatOllama integration."""
    
    def __init__(self, model: str = "llama3.1:8b"):
        if not OLLAMA_AVAILABLE:
            raise ImportError("Install: pip install langchain-ollama")
        
        self.llm = ChatOllama(
            model=model,
            temperature=0.3,
        )
        self.model = model
    
    def chat(self, user_input: str, system: str = None) -> str:
        """Simple chat with the local model."""
        messages = []
        
        if system:
            messages.append(SystemMessage(content=system))
        
        messages.append(HumanMessage(content=user_input))
        
        response = self.llm.invoke(messages)
        return response.content
    
    def stream_chat(self, user_input: str) -> Generator[str, None, None]:
        """Stream response tokens."""
        messages = [HumanMessage(content=user_input)]
        
        for chunk in self.llm.stream(messages):
            if chunk.content:
                yield chunk.content


# =============================================================================
# 5. Demo Functions
# =============================================================================

def demo_basic_chat():
    """Demo basic Ollama chat."""
    print("=" * 60)
    print("DEMO 1: Basic Ollama Chat")
    print("=" * 60)
    
    client = OllamaClient()
    available = client.list_models()
    
    print(f"\nAvailable models: {available or ['(none pulled yet)']}")
    
    if not available:
        print("\nRun: ollama pull llama3.2")
        return
    
    model = available[0]
    print(f"\nUsing model: {model}")
    
    response = client.chat(
        messages=[{"role": "user", "content": "What is an AI agent in 2 sentences?"}],
        model=model,
        temperature=0.7
    )
    
    print(f"\nResponse: {response.content}")
    print(f"Stats: {response.eval_count} tokens | {response.tokens_per_second:.1f} tok/s | {response.total_duration_ms:.0f}ms")


def demo_structured_output():
    """Demo JSON structured output from local model."""
    print("\n" + "=" * 60)
    print("DEMO 2: Structured JSON Output")
    print("=" * 60)
    
    client = OllamaClient()
    available = client.list_models()
    if not available:
        print("No models available. Run: ollama pull llama3.2")
        return
    
    schema = {
        "task": "string",
        "subtasks": ["string"],
        "difficulty": "easy|medium|hard",
        "estimated_hours": "number"
    }
    
    result = client.generate_structured(
        prompt="Break down the task: 'Build a REST API for a todo app'",
        schema=schema,
        model=available[0]
    )
    
    print(f"\nStructured output:")
    print(json.dumps(result, indent=2))


def demo_local_agent():
    """Demo a fully local agent."""
    print("\n" + "=" * 60)
    print("DEMO 3: Fully Local Agent (No API Keys!)")
    print("=" * 60)
    
    client = OllamaClient()
    available = client.list_models()
    if not available:
        print("No models available. Run: ollama pull llama3.1:8b")
        return
    
    # Define tools
    def calculate(expression: str) -> float:
        """Perform math calculation."""
        allowed = set("0123456789+-*/().^ ")
        if all(c in allowed for c in expression):
            return eval(expression.replace("^", "**"))
        return "Invalid expression"
    
    def get_info(topic: str) -> str:
        """Get basic information about a topic."""
        facts = {
            "python": "Python is a high-level programming language created in 1991.",
            "ai": "Artificial Intelligence enables machines to simulate human intelligence.",
            "llm": "Large Language Models are neural networks trained on vast text datasets.",
        }
        for key, fact in facts.items():
            if key in topic.lower():
                return fact
        return f"No specific info about '{topic}' in local knowledge base."
    
    tools = [
        AgentTool("calculate", "Perform mathematical calculations",
                  {"expression": "math expression"}, calculate),
        AgentTool("get_info", "Get information about a topic",
                  {"topic": "topic to look up"}, get_info),
    ]
    
    model = available[0]
    agent = LocalOllamaAgent(tools=tools, model=model, max_iterations=5)
    
    result = agent.run("What is 15 * 8 + 12? Also tell me about Python.")
    

def demo_streaming():
    """Demo streaming response."""
    print("\n" + "=" * 60)
    print("DEMO 4: Streaming Response")
    print("=" * 60)
    
    client = OllamaClient()
    available = client.list_models()
    if not available:
        return
    
    print(f"\nStreaming from {available[0]}:")
    print("-" * 40)
    
    for token in client.stream_chat(
        messages=[{"role": "user", "content": "List 3 benefits of local LLMs in one sentence each."}],
        model=available[0]
    ):
        print(token, end="", flush=True)
    print("\n")


def main():
    print("=" * 60)
    print("OLLAMA LOCAL AI AGENTS")
    print("=" * 60)
    print("""
🏠 Fully local AI - no cloud, no API keys, no costs!

SETUP:
1. Install Ollama: https://ollama.ai
2. Pull a model: ollama pull llama3.2
3. Run this script

AVAILABLE DEMOS:
- Basic chat
- Structured JSON output
- Local ReAct agent
- Streaming responses
    """)
    
    print("\n📋 RECOMMENDED MODELS:")
    print("-" * 60)
    for name, info in list(RECOMMENDED_MODELS.items())[:5]:
        best_for = ", ".join(info["best_for"][:2])
        print(f"  • {name:<25} [{info['size']}] - {best_for}")
    
    if OLLAMA_AVAILABLE:
        demo_basic_chat()
        demo_structured_output()
        demo_local_agent()
        demo_streaming()
    else:
        print("\n⚠️  Install ollama: pip install ollama langchain-ollama")


if __name__ == "__main__":
    main()
