"""
Module 2.2: Tool Registry System
================================

A dynamic tool registration system that allows agents to discover,
validate, and execute tools at runtime.
"""

import inspect
import json
from typing import Any, Callable, Optional, get_type_hints
from dataclasses import dataclass, field
from functools import wraps
from enum import Enum


# =============================================================================
# 1. Data Structures
# =============================================================================

class ToolCategory(Enum):
    """Categories for organizing tools."""
    SEARCH = "search"
    CALCULATION = "calculation"
    DATA = "data"
    COMMUNICATION = "communication"
    FILE = "file"
    API = "api"
    UTILITY = "utility"


@dataclass
class ToolParameter:
    """Represents a tool parameter."""
    name: str
    type: str
    description: str
    required: bool = True
    default: Any = None
    enum: Optional[list] = None


@dataclass
class ToolDefinition:
    """Complete definition of a tool."""
    name: str
    description: str
    parameters: list[ToolParameter]
    function: Callable
    category: ToolCategory = ToolCategory.UTILITY
    requires_confirmation: bool = False
    metadata: dict = field(default_factory=dict)
    
    def to_openai_schema(self) -> dict:
        """Convert to OpenAI function calling schema."""
        properties = {}
        required = []
        
        for param in self.parameters:
            prop = {
                "type": param.type,
                "description": param.description
            }
            if param.enum:
                prop["enum"] = param.enum
            if param.default is not None:
                prop["default"] = param.default
            
            properties[param.name] = prop
            
            if param.required:
                required.append(param.name)
        
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required
                }
            }
        }


@dataclass
class ToolResult:
    """Standardized tool execution result."""
    success: bool
    data: Any
    error: Optional[str] = None
    metadata: dict = field(default_factory=dict)
    
    def to_json(self) -> str:
        """Convert result to JSON string for LLM consumption."""
        if self.success:
            return json.dumps({"result": self.data})
        return json.dumps({"error": self.error})


# =============================================================================
# 2. Tool Decorator
# =============================================================================

def tool(
    name: Optional[str] = None,
    description: Optional[str] = None,
    category: ToolCategory = ToolCategory.UTILITY,
    requires_confirmation: bool = False
):
    """
    Decorator to register a function as a tool.
    
    Usage:
        @tool(name="search", description="Search the web", category=ToolCategory.SEARCH)
        def search_web(query: str, limit: int = 10) -> dict:
            '''Search the web for information.
            
            Args:
                query: The search query
                limit: Maximum results to return
            '''
            # Implementation
            pass
    """
    def decorator(func: Callable) -> Callable:
        # Get function metadata
        func_name = name or func.__name__
        func_description = description or func.__doc__ or "No description available"
        
        # Parse parameters from type hints and docstring
        hints = get_type_hints(func)
        sig = inspect.signature(func)
        
        parameters = []
        for param_name, param in sig.parameters.items():
            if param_name in ('self', 'cls'):
                continue
            
            # Determine type
            param_type = "string"  # default
            if param_name in hints:
                hint = hints[param_name]
                if hint == int:
                    param_type = "integer"
                elif hint == float:
                    param_type = "number"
                elif hint == bool:
                    param_type = "boolean"
                elif hint == list:
                    param_type = "array"
                elif hint == dict:
                    param_type = "object"
            
            # Determine if required and default value
            required = param.default == inspect.Parameter.empty
            default = None if required else param.default
            
            # Try to extract description from docstring
            param_description = f"Parameter: {param_name}"
            if func.__doc__:
                # Simple docstring parsing for Args section
                doc_lines = func.__doc__.split('\n')
                for i, line in enumerate(doc_lines):
                    if param_name + ':' in line or param_name + ' :' in line:
                        # Extract description after the colon
                        desc_part = line.split(':', 1)[-1].strip()
                        param_description = desc_part
                        break
            
            parameters.append(ToolParameter(
                name=param_name,
                type=param_type,
                description=param_description,
                required=required,
                default=default
            ))
        
        # Create tool definition
        tool_def = ToolDefinition(
            name=func_name,
            description=func_description.split('\n')[0].strip(),  # First line
            parameters=parameters,
            function=func,
            category=category,
            requires_confirmation=requires_confirmation
        )
        
        # Attach metadata to function
        func._tool_definition = tool_def
        
        @wraps(func)
        def wrapper(*args, **kwargs):
            try:
                result = func(*args, **kwargs)
                return ToolResult(success=True, data=result)
            except Exception as e:
                return ToolResult(success=False, data=None, error=str(e))
        
        wrapper._tool_definition = tool_def
        return wrapper
    
    return decorator


# =============================================================================
# 3. Tool Registry
# =============================================================================

class ToolRegistry:
    """
    Central registry for managing tools.
    
    Features:
    - Dynamic tool registration
    - Tool discovery by category
    - Schema generation for LLM
    - Safe tool execution
    """
    
    def __init__(self):
        self._tools: dict[str, ToolDefinition] = {}
        self._categories: dict[ToolCategory, list[str]] = {cat: [] for cat in ToolCategory}
    
    def register(self, tool_func: Callable) -> None:
        """Register a decorated tool function."""
        if not hasattr(tool_func, '_tool_definition'):
            raise ValueError(f"Function {tool_func.__name__} is not decorated with @tool")
        
        tool_def = tool_func._tool_definition
        self._tools[tool_def.name] = tool_def
        self._categories[tool_def.category].append(tool_def.name)
    
    def register_function(
        self,
        func: Callable,
        name: str,
        description: str,
        parameters: list[ToolParameter],
        category: ToolCategory = ToolCategory.UTILITY
    ) -> None:
        """Register a function as a tool programmatically."""
        tool_def = ToolDefinition(
            name=name,
            description=description,
            parameters=parameters,
            function=func,
            category=category
        )
        self._tools[name] = tool_def
        self._categories[category].append(name)
    
    def unregister(self, name: str) -> bool:
        """Remove a tool from the registry."""
        if name in self._tools:
            tool_def = self._tools[name]
            self._categories[tool_def.category].remove(name)
            del self._tools[name]
            return True
        return False
    
    def get(self, name: str) -> Optional[ToolDefinition]:
        """Get a tool by name."""
        return self._tools.get(name)
    
    def list_tools(self, category: Optional[ToolCategory] = None) -> list[str]:
        """List all tool names, optionally filtered by category."""
        if category:
            return self._categories[category].copy()
        return list(self._tools.keys())
    
    def get_schemas(self, tool_names: Optional[list[str]] = None) -> list[dict]:
        """Get OpenAI schemas for tools."""
        names = tool_names or list(self._tools.keys())
        return [self._tools[name].to_openai_schema() for name in names if name in self._tools]
    
    def execute(self, name: str, arguments: dict) -> ToolResult:
        """Execute a tool by name with given arguments."""
        tool_def = self._tools.get(name)
        
        if not tool_def:
            return ToolResult(success=False, data=None, error=f"Unknown tool: {name}")
        
        try:
            # Validate required parameters
            for param in tool_def.parameters:
                if param.required and param.name not in arguments:
                    return ToolResult(
                        success=False,
                        data=None,
                        error=f"Missing required parameter: {param.name}"
                    )
            
            # Execute the tool
            result = tool_def.function(**arguments)
            
            # Handle ToolResult wrapper
            if isinstance(result, ToolResult):
                return result
            
            return ToolResult(success=True, data=result)
            
        except TypeError as e:
            return ToolResult(success=False, data=None, error=f"Parameter error: {str(e)}")
        except Exception as e:
            return ToolResult(success=False, data=None, error=f"Execution error: {str(e)}")
    
    def execute_from_json(self, name: str, arguments_json: str) -> ToolResult:
        """Execute a tool with JSON string arguments (from LLM)."""
        try:
            arguments = json.loads(arguments_json)
            return self.execute(name, arguments)
        except json.JSONDecodeError as e:
            return ToolResult(success=False, data=None, error=f"Invalid JSON: {str(e)}")
    
    def get_tool_descriptions(self) -> str:
        """Get human-readable descriptions of all tools."""
        lines = ["Available Tools:", "=" * 40]
        
        for name, tool_def in self._tools.items():
            lines.append(f"\n📌 {name}")
            lines.append(f"   Description: {tool_def.description}")
            lines.append(f"   Category: {tool_def.category.value}")
            lines.append("   Parameters:")
            for param in tool_def.parameters:
                req = "*" if param.required else ""
                lines.append(f"     - {param.name}{req} ({param.type}): {param.description}")
        
        return "\n".join(lines)


# =============================================================================
# 4. Global Registry Instance
# =============================================================================

# Global registry for convenience
_global_registry = ToolRegistry()


def get_global_registry() -> ToolRegistry:
    """Get the global tool registry instance."""
    return _global_registry


def register_tool(func: Callable) -> Callable:
    """Register a tool to the global registry."""
    _global_registry.register(func)
    return func


# =============================================================================
# 5. Example Tools
# =============================================================================

@tool(
    name="calculate",
    description="Perform mathematical calculations",
    category=ToolCategory.CALCULATION
)
def calculate(expression: str) -> dict:
    """Evaluate a mathematical expression safely using AST (never eval()).
    
    Args:
        expression: Mathematical expression to evaluate (e.g., "2 + 2 * 3")
    
    Security: eval() is forbidden. This uses AST parsing with a
    whitelist of safe operators, preventing code injection.
    """
    import ast
    import operator as op
    
    SAFE_OPS = {
        ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul,
        ast.Div: op.truediv, ast.Mod: op.mod, ast.Pow: op.pow,
        ast.UAdd: op.pos, ast.USub: op.neg, ast.FloorDiv: op.floordiv,
    }
    
    def _eval(node):
        if isinstance(node, ast.Constant):
            return node.value
        elif isinstance(node, ast.BinOp):
            if type(node.op) not in SAFE_OPS:
                raise ValueError(f"Unsafe operation: {type(node.op).__name__}")
            l, r = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(r) > 100:
                raise ValueError("Exponent too large")
            return SAFE_OPS[type(node.op)](l, r)
        elif isinstance(node, ast.UnaryOp):
            if type(node.op) not in SAFE_OPS:
                raise ValueError("Unsafe unary op")
            return SAFE_OPS[type(node.op)](_eval(node.operand))
        else:
            raise ValueError(f"Disallowed node: {type(node).__name__}")
    
    if len(expression) > 200:
        raise ValueError("Expression too long (max 200 chars)")
    
    result = _eval(ast.parse(expression, mode='eval').body)
    return {"expression": expression, "result": round(float(result), 10)}


@tool(
    name="search_web",
    description="Search the web for information",
    category=ToolCategory.SEARCH
)
def search_web(query: str, limit: int = 5) -> dict:
    """Search the web for relevant information.
    
    Args:
        query: The search query string
        limit: Maximum number of results to return
    """
    # Simulated search results
    results = [
        {"title": f"Result {i+1} for: {query}", "url": f"https://example.com/{i}"}
        for i in range(min(limit, 5))
    ]
    return {"query": query, "results": results}


@tool(
    name="get_current_time",
    description="Get the current date and time",
    category=ToolCategory.UTILITY
)
def get_current_time() -> dict:
    """Get the current date and time."""
    from datetime import datetime
    now = datetime.now()
    return {
        "datetime": now.isoformat(),
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S")
    }


@tool(
    name="send_email",
    description="Send an email to a recipient",
    category=ToolCategory.COMMUNICATION,
    requires_confirmation=True
)
def send_email(to: str, subject: str, body: str) -> dict:
    """Send an email (simulated).
    
    Args:
        to: Recipient email address
        subject: Email subject line
        body: Email body content
    """
    # Simulated email sending
    return {
        "status": "sent",
        "to": to,
        "subject": subject,
        "message_id": "msg_12345"
    }


# =============================================================================
# 6. Demonstration
# =============================================================================

def main():
    """Demonstrate the tool registry system."""
    
    print("=" * 60)
    print("TOOL REGISTRY SYSTEM DEMONSTRATION")
    print("=" * 60)
    
    # Create registry and register tools
    registry = ToolRegistry()
    registry.register(calculate)
    registry.register(search_web)
    registry.register(get_current_time)
    registry.register(send_email)
    
    # List all tools
    print("\nRegistered Tools:")
    print(registry.get_tool_descriptions())
    
    # Get OpenAI schemas
    print("\nOpenAI Schemas (auto-generated from type hints):")
    schemas = registry.get_schemas()
    for schema in schemas:
        fn = schema['function']
        req = fn['parameters'].get('required', [])
        print(f"  - {fn['name']} (required: {req})")
    
    # Execute tools — happy path
    print("\nExecution Examples (Happy Path):")
    print("-" * 40)
    
    result = registry.execute("calculate", {"expression": "15 * 3 + 7"})
    print(f"calculate('15 * 3 + 7'): {result.data}")
    
    result = registry.execute("search_web", {"query": "AI agents", "limit": 3})
    print(f"search_web('AI agents', 3): {len(result.data['results'])} results")
    
    result = registry.execute("get_current_time", {})
    print(f"get_current_time(): {result.data['datetime']}")
    
    # Execute from JSON (as the LLM sends it)
    print("\nExecuting from JSON (LLM format):")
    json_args = '{"expression": "100 / 4"}'
    result = registry.execute_from_json("calculate", json_args)
    print(f"100 / 4 = {result.to_json()}")
    
    # Edge cases and error handling
    print("\nEdge Cases & Error Handling:")
    print("-" * 40)
    
    cases = [
        ("unknown_tool",   {},                          "Unknown tool"),
        ("calculate",      {},                          "Missing required param"),
        ("calculate",      {"expression": "10 / 0"},    "Division by zero"),
        ("calculate",      {"expression": "2 ** 1000"}, "Exponent too large"),
        ("calculate",      {"expression": "__import__"},"Code injection attempt"),
    ]
    
    for tool_name, args, description in cases:
        result = registry.execute(tool_name, args)
        status = "OK" if result.success else "ERROR"
        print(f"  [{status}] {description:30s}: {result.error or result.data}")
    
    # Confirmation check (dangerous tools)
    print("\nConfirmation Required Tools:")
    email_tool = registry.get("send_email")
    if email_tool and email_tool.requires_confirmation:
        print(f"  'send_email' requires_confirmation=True")
        print(f"  In production: pause here for human approval before executing")
    
    # Schema filtering by category
    print("\nSchema Filtering by Category:")
    calc_tools = registry.list_tools(category=ToolCategory.CALCULATION)
    print(f"  CALCULATION tools: {calc_tools}")
    comm_tools = registry.list_tools(category=ToolCategory.COMMUNICATION)
    print(f"  COMMUNICATION tools: {comm_tools}")


if __name__ == "__main__":
    main()
