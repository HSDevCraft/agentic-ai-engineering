"""
Module: Open Source LLMs - Ollama Tool Calling
===============================================

Advanced tool calling with local models.
Models that support native function calling:
- llama3.1, llama3.2 (native tool use)
- mistral:7b-instruct (function calling)
- qwen2.5 (native tool calling)
- deepseek-r1 (tool use with reasoning)
"""

import json
import inspect
from typing import Any, Callable, Dict, List, Optional, get_type_hints
from dataclasses import dataclass
from functools import wraps

try:
    import ollama
    from langchain_ollama import ChatOllama
    from langchain_core.tools import tool
    from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
    from langchain.agents import AgentExecutor, create_tool_calling_agent
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False


# =============================================================================
# 1. Native Ollama Tool Calling
# =============================================================================

def python_type_to_json(annotation) -> str:
    """Map Python type annotations to JSON schema types."""
    mapping = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}
    return mapping.get(annotation, "string")


def function_to_ollama_tool(func: Callable) -> Dict:
    """Convert a Python function to Ollama tool format."""
    sig = inspect.signature(func)
    hints = get_type_hints(func) if hasattr(func, "__annotations__") else {}
    doc = inspect.getdoc(func) or ""

    # Parse Args section from docstring
    param_docs = {}
    if "Args:" in doc:
        args_text = doc.split("Args:")[1].split("\n\n")[0]
        for line in args_text.strip().splitlines():
            line = line.strip()
            if ":" in line:
                k, v = line.split(":", 1)
                param_docs[k.strip()] = v.strip()

    properties = {}
    required = []
    for name, param in sig.parameters.items():
        if name in ("self", "cls"):
            continue
        json_type = python_type_to_json(hints.get(name, str))
        properties[name] = {
            "type": json_type,
            "description": param_docs.get(name, f"The {name} parameter"),
        }
        if param.default is inspect.Parameter.empty:
            required.append(name)

    return {
        "type": "function",
        "function": {
            "name": func.__name__,
            "description": doc.split("\n")[0],
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


class OllamaToolAgent:
    """
    Agent using Ollama's native tool/function calling API.
    Works best with: llama3.1, llama3.2, qwen2.5, mistral
    """

    def __init__(self, model: str = "llama3.1:8b", host: str = "http://localhost:11434"):
        if not OLLAMA_AVAILABLE:
            raise ImportError("pip install ollama")
        self.model = model
        self.client = ollama.Client(host=host)
        self.tools: Dict[str, Callable] = {}
        self.tool_schemas: List[Dict] = []

    def register_tool(self, func: Callable):
        """Register a function as a callable tool."""
        schema = function_to_ollama_tool(func)
        self.tools[func.__name__] = func
        self.tool_schemas.append(schema)
        return func  # allows use as decorator

    def run(self, query: str, verbose: bool = True) -> str:
        """Run agent with native tool calling loop."""
        messages = [{"role": "user", "content": query}]

        if verbose:
            print(f"\n🤖 Ollama Tool Agent ({self.model})")
            print(f"📝 Query: {query}\n")

        for iteration in range(10):
            response = self.client.chat(
                model=self.model,
                messages=messages,
                tools=self.tool_schemas,
            )

            msg = response["message"]
            messages.append(msg)

            # Check for tool calls
            tool_calls = msg.get("tool_calls", [])

            if not tool_calls:
                # No more tool calls — final answer
                answer = msg.get("content", "")
                if verbose:
                    print(f"\n✅ Final: {answer}")
                return answer

            # Execute each tool call
            for tc in tool_calls:
                fn_name = tc["function"]["name"]
                fn_args = tc["function"].get("arguments", {})

                if verbose:
                    print(f"  [{iteration+1}] 🔧 {fn_name}({fn_args})")

                if fn_name in self.tools:
                    try:
                        result = self.tools[fn_name](**fn_args)
                        result_str = json.dumps(result) if isinstance(result, (dict, list)) else str(result)
                    except Exception as e:
                        result_str = f"Error: {e}"
                else:
                    result_str = f"Unknown tool: {fn_name}"

                if verbose:
                    print(f"       👁️  {result_str[:80]}")

                messages.append({
                    "role": "tool",
                    "content": result_str,
                })

        return "Max iterations reached."


# =============================================================================
# 2. LangChain Tool-Calling Agent with Ollama
# =============================================================================

class LangChainLocalToolAgent:
    """
    LangChain agent backed by a local Ollama model.
    Uses LangChain's tool-calling abstraction.
    """

    def __init__(self, model: str = "llama3.1:8b"):
        if not OLLAMA_AVAILABLE:
            raise ImportError("pip install langchain-ollama langchain")
        self.llm = ChatOllama(model=model, temperature=0)
        self._tools = []

    def add_tool(self, func: Callable, name: str = None, description: str = None):
        """Add a LangChain tool from a Python function."""
        from langchain_core.tools import StructuredTool
        lc_tool = StructuredTool.from_function(
            func=func,
            name=name or func.__name__,
            description=description or (inspect.getdoc(func) or "").split("\n")[0],
        )
        self._tools.append(lc_tool)

    def run(self, query: str) -> str:
        """Run the agent."""
        llm_with_tools = self.llm.bind_tools(self._tools)

        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant. Use tools to answer questions."),
            MessagesPlaceholder("chat_history", optional=True),
            ("human", "{input}"),
            MessagesPlaceholder("agent_scratchpad"),
        ])

        agent = create_tool_calling_agent(llm_with_tools, self._tools, prompt)
        executor = AgentExecutor(agent=agent, tools=self._tools, verbose=True)
        result = executor.invoke({"input": query})
        return result.get("output", "")


# =============================================================================
# 3. Example Tools
# =============================================================================

def get_weather(city: str, unit: str = "celsius") -> Dict:
    """Get current weather for a city.

    Args:
        city: Name of the city
        unit: Temperature unit, either celsius or fahrenheit
    """
    # Mock — replace with real API (OpenWeatherMap, etc.)
    data = {
        "tokyo": {"temp": 22, "condition": "sunny", "humidity": 60},
        "london": {"temp": 15, "condition": "cloudy", "humidity": 80},
        "new york": {"temp": 18, "condition": "partly cloudy", "humidity": 65},
    }
    weather = data.get(city.lower(), {"temp": 20, "condition": "unknown", "humidity": 50})
    temp = weather["temp"]
    if unit == "fahrenheit":
        temp = round(temp * 9 / 5 + 32, 1)
    return {"city": city, "temperature": temp, "unit": unit, "condition": weather["condition"]}


def web_search(query: str, max_results: int = 3) -> List[Dict]:
    """Search the web for information.

    Args:
        query: Search query string
        max_results: Maximum number of results to return
    """
    # Mock — replace with DuckDuckGo, SerpAPI, Tavily, etc.
    return [
        {"title": f"Result {i+1} for '{query}'", "url": f"https://example.com/{i}", "snippet": f"Relevant info about {query}..."}
        for i in range(min(max_results, 3))
    ]


def calculate(expression: str) -> float:
    """Evaluate a mathematical expression.

    Args:
        expression: A safe mathematical expression (numbers and operators only)
    """
    allowed = set("0123456789+-*/().^ ")
    if not all(c in allowed for c in expression):
        raise ValueError("Only basic math operators allowed")
    return eval(expression.replace("^", "**"))


def run_python_code(code: str) -> str:
    """Execute a small Python code snippet and return the output.

    Args:
        code: Python code to execute (single expressions or simple statements)
    """
    import io, contextlib
    output = io.StringIO()
    try:
        with contextlib.redirect_stdout(output):
            exec(code, {"__builtins__": {"print": print, "range": range, "len": len}})
        return output.getvalue() or "Executed successfully (no output)"
    except Exception as e:
        return f"Error: {e}"


# =============================================================================
# 4. Demo
# =============================================================================

def main():
    print("=" * 60)
    print("OLLAMA NATIVE TOOL CALLING")
    print("=" * 60)

    if not OLLAMA_AVAILABLE:
        print("Install: pip install ollama langchain-ollama")
        return

    client = ollama.Client()
    try:
        models = [m["name"] for m in client.list().get("models", [])]
    except Exception:
        models = []

    if not models:
        print("\nNo models available. Pull one first:")
        print("  ollama pull llama3.1:8b")
        return

    # Prefer llama3.1 for best tool support
    preferred = [m for m in models if "llama3.1" in m or "qwen2.5" in m]
    model = preferred[0] if preferred else models[0]
    print(f"\n✅ Using model: {model}")

    # --- Native Tool Agent ---
    print("\n" + "-" * 40)
    print("Native Ollama Tool Agent")
    print("-" * 40)

    agent = OllamaToolAgent(model=model)
    agent.register_tool(get_weather)
    agent.register_tool(calculate)
    agent.register_tool(web_search)

    agent.run("What is the weather in Tokyo? Also, what is 15 * 8 + 22?")

    # --- Show schema generation ---
    print("\n" + "-" * 40)
    print("Auto-Generated Tool Schema")
    print("-" * 40)
    schema = function_to_ollama_tool(get_weather)
    print(json.dumps(schema, indent=2))


if __name__ == "__main__":
    main()
