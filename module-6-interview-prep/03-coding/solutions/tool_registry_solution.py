"""
Module 6 - Coding Challenge Solution: Tool Registry
====================================================

Complete solution for implementing a production-ready tool registry.

Challenge Requirements:
1. Register functions as tools with metadata
2. Generate OpenAI-compatible schemas
3. Execute tools safely with error handling
4. Support for async tools
5. Tool validation and documentation
"""

import os
import json
import asyncio
import inspect
from typing import (
    Callable, Dict, Any, Optional, List, Union, 
    get_type_hints, get_origin, get_args, TypeVar, Awaitable
)
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from functools import wraps
import traceback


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
    UTILITY = "utility"


@dataclass
class ToolParameter:
    """Definition of a tool parameter."""
    name: str
    type: str
    description: str
    required: bool = True
    default: Any = None
    enum: Optional[List[Any]] = None
    
    def to_schema(self) -> dict:
        """Convert to JSON schema format."""
        schema = {
            "type": self.type,
            "description": self.description
        }
        if self.enum:
            schema["enum"] = self.enum
        if self.default is not None:
            schema["default"] = self.default
        return schema


@dataclass
class ToolDefinition:
    """Complete definition of a tool."""
    name: str
    description: str
    function: Callable
    parameters: List[ToolParameter]
    category: ToolCategory = ToolCategory.UTILITY
    is_async: bool = False
    requires_confirmation: bool = False
    timeout_seconds: float = 30.0
    rate_limit: Optional[int] = None  # calls per minute
    enabled: bool = True
    
    # Metadata
    created_at: datetime = field(default_factory=datetime.now)
    call_count: int = 0
    error_count: int = 0
    total_execution_time: float = 0.0
    
    def to_openai_schema(self) -> dict:
        """Generate OpenAI function calling schema."""
        properties = {}
        required = []
        
        for param in self.parameters:
            properties[param.name] = param.to_schema()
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
    
    @property
    def avg_execution_time(self) -> float:
        """Average execution time in seconds."""
        if self.call_count == 0:
            return 0.0
        return self.total_execution_time / self.call_count


@dataclass
class ToolResult:
    """Result from tool execution."""
    tool_name: str
    success: bool
    result: Any = None
    error: Optional[str] = None
    execution_time_ms: float = 0.0
    timestamp: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> dict:
        return {
            "tool_name": self.tool_name,
            "success": self.success,
            "result": self.result,
            "error": self.error,
            "execution_time_ms": self.execution_time_ms,
            "timestamp": self.timestamp.isoformat()
        }


# =============================================================================
# 2. Type Conversion Utilities
# =============================================================================

def python_type_to_json_type(python_type) -> str:
    """Convert Python type hint to JSON schema type."""
    type_mapping = {
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
        list: "array",
        dict: "object",
        type(None): "null"
    }
    
    # Handle Optional types
    origin = get_origin(python_type)
    if origin is Union:
        args = get_args(python_type)
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return python_type_to_json_type(non_none[0])
    
    # Handle List types
    if origin is list:
        return "array"
    
    # Handle Dict types
    if origin is dict:
        return "object"
    
    return type_mapping.get(python_type, "string")


def extract_parameters_from_function(func: Callable) -> List[ToolParameter]:
    """Extract parameter definitions from function signature and docstring."""
    sig = inspect.signature(func)
    hints = get_type_hints(func) if hasattr(func, '__annotations__') else {}
    
    # Parse docstring for parameter descriptions
    doc = inspect.getdoc(func) or ""
    param_docs = {}
    
    # Simple docstring parsing (Args: section)
    if "Args:" in doc:
        args_section = doc.split("Args:")[1].split("Returns:")[0] if "Returns:" in doc else doc.split("Args:")[1]
        for line in args_section.strip().split("\n"):
            line = line.strip()
            if ":" in line:
                param_name = line.split(":")[0].strip()
                param_desc = ":".join(line.split(":")[1:]).strip()
                param_docs[param_name] = param_desc
    
    parameters = []
    for name, param in sig.parameters.items():
        if name in ['self', 'cls', 'ctx', 'context']:
            continue
        
        python_type = hints.get(name, str)
        json_type = python_type_to_json_type(python_type)
        
        is_required = param.default == inspect.Parameter.empty
        default = None if is_required else param.default
        
        # Check if Optional
        origin = get_origin(python_type)
        if origin is Union:
            args = get_args(python_type)
            if type(None) in args:
                is_required = False
        
        parameters.append(ToolParameter(
            name=name,
            type=json_type,
            description=param_docs.get(name, f"Parameter: {name}"),
            required=is_required,
            default=default
        ))
    
    return parameters


# =============================================================================
# 3. Tool Registry
# =============================================================================

class ToolRegistry:
    """
    Production-ready tool registry with:
    - Automatic schema generation
    - Safe execution with timeout
    - Rate limiting
    - Metrics collection
    - Async support
    """
    
    def __init__(self):
        self._tools: Dict[str, ToolDefinition] = {}
        self._rate_limit_tracker: Dict[str, List[datetime]] = {}
        self._execution_hooks: List[Callable] = []
    
    # =========================================================================
    # Registration
    # =========================================================================
    
    def register(
        self,
        name: Optional[str] = None,
        description: Optional[str] = None,
        category: ToolCategory = ToolCategory.UTILITY,
        requires_confirmation: bool = False,
        timeout: float = 30.0,
        rate_limit: Optional[int] = None
    ) -> Callable:
        """
        Decorator to register a function as a tool.
        
        Usage:
            @registry.register(name="search", description="Search the web")
            def search_web(query: str, limit: int = 10) -> list:
                '''Search the web for information.
                
                Args:
                    query: Search query string
                    limit: Maximum results to return
                '''
                return [...]
        """
        def decorator(func: Callable) -> Callable:
            tool_name = name or func.__name__
            tool_desc = description or inspect.getdoc(func) or f"Tool: {tool_name}"
            
            # Extract first line of docstring as description
            if '\n' in tool_desc:
                tool_desc = tool_desc.split('\n')[0]
            
            parameters = extract_parameters_from_function(func)
            is_async = asyncio.iscoroutinefunction(func)
            
            tool = ToolDefinition(
                name=tool_name,
                description=tool_desc,
                function=func,
                parameters=parameters,
                category=category,
                is_async=is_async,
                requires_confirmation=requires_confirmation,
                timeout_seconds=timeout,
                rate_limit=rate_limit
            )
            
            self._tools[tool_name] = tool
            
            @wraps(func)
            def wrapper(*args, **kwargs):
                return self.execute(tool_name, kwargs)
            
            return wrapper
        
        return decorator
    
    def register_function(
        self,
        func: Callable,
        name: Optional[str] = None,
        description: Optional[str] = None,
        **kwargs
    ):
        """Register a function directly (non-decorator)."""
        decorator = self.register(name=name, description=description, **kwargs)
        decorator(func)
    
    def unregister(self, name: str):
        """Unregister a tool."""
        if name in self._tools:
            del self._tools[name]
    
    # =========================================================================
    # Execution
    # =========================================================================
    
    def execute(self, tool_name: str, arguments: Dict[str, Any]) -> ToolResult:
        """
        Execute a tool safely with error handling.
        
        Args:
            tool_name: Name of the tool to execute
            arguments: Arguments to pass to the tool
            
        Returns:
            ToolResult with success status and result/error
        """
        import time
        start_time = time.time()
        
        # Check tool exists
        if tool_name not in self._tools:
            return ToolResult(
                tool_name=tool_name,
                success=False,
                error=f"Tool not found: {tool_name}"
            )
        
        tool = self._tools[tool_name]
        
        # Check if enabled
        if not tool.enabled:
            return ToolResult(
                tool_name=tool_name,
                success=False,
                error=f"Tool is disabled: {tool_name}"
            )
        
        # Check rate limit
        if not self._check_rate_limit(tool):
            return ToolResult(
                tool_name=tool_name,
                success=False,
                error=f"Rate limit exceeded for: {tool_name}"
            )
        
        # Validate arguments
        validation_error = self._validate_arguments(tool, arguments)
        if validation_error:
            return ToolResult(
                tool_name=tool_name,
                success=False,
                error=validation_error
            )
        
        # Execute with timeout
        try:
            if tool.is_async:
                # Run async function
                result = asyncio.run(
                    asyncio.wait_for(
                        tool.function(**arguments),
                        timeout=tool.timeout_seconds
                    )
                )
            else:
                # Run sync function with timeout using threading
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    future = executor.submit(tool.function, **arguments)
                    result = future.result(timeout=tool.timeout_seconds)
            
            execution_time = (time.time() - start_time) * 1000
            
            # Update metrics
            tool.call_count += 1
            tool.total_execution_time += execution_time / 1000
            
            # Run hooks
            for hook in self._execution_hooks:
                try:
                    hook(tool_name, arguments, result, None)
                except:
                    pass
            
            return ToolResult(
                tool_name=tool_name,
                success=True,
                result=result,
                execution_time_ms=execution_time
            )
            
        except asyncio.TimeoutError:
            tool.error_count += 1
            return ToolResult(
                tool_name=tool_name,
                success=False,
                error=f"Tool execution timed out after {tool.timeout_seconds}s",
                execution_time_ms=(time.time() - start_time) * 1000
            )
            
        except Exception as e:
            tool.error_count += 1
            error_msg = f"{type(e).__name__}: {str(e)}"
            
            # Run hooks with error
            for hook in self._execution_hooks:
                try:
                    hook(tool_name, arguments, None, e)
                except:
                    pass
            
            return ToolResult(
                tool_name=tool_name,
                success=False,
                error=error_msg,
                execution_time_ms=(time.time() - start_time) * 1000
            )
    
    async def execute_async(self, tool_name: str, arguments: Dict[str, Any]) -> ToolResult:
        """Async version of execute."""
        # Similar implementation but native async
        import time
        start_time = time.time()
        
        if tool_name not in self._tools:
            return ToolResult(tool_name=tool_name, success=False, error=f"Tool not found: {tool_name}")
        
        tool = self._tools[tool_name]
        
        if not tool.enabled:
            return ToolResult(tool_name=tool_name, success=False, error=f"Tool disabled: {tool_name}")
        
        try:
            if tool.is_async:
                result = await asyncio.wait_for(
                    tool.function(**arguments),
                    timeout=tool.timeout_seconds
                )
            else:
                loop = asyncio.get_event_loop()
                result = await asyncio.wait_for(
                    loop.run_in_executor(None, lambda: tool.function(**arguments)),
                    timeout=tool.timeout_seconds
                )
            
            tool.call_count += 1
            return ToolResult(
                tool_name=tool_name,
                success=True,
                result=result,
                execution_time_ms=(time.time() - start_time) * 1000
            )
            
        except Exception as e:
            tool.error_count += 1
            return ToolResult(
                tool_name=tool_name,
                success=False,
                error=str(e),
                execution_time_ms=(time.time() - start_time) * 1000
            )
    
    # =========================================================================
    # Validation
    # =========================================================================
    
    def _validate_arguments(self, tool: ToolDefinition, arguments: Dict[str, Any]) -> Optional[str]:
        """Validate arguments against tool parameters."""
        # Check required parameters
        for param in tool.parameters:
            if param.required and param.name not in arguments:
                return f"Missing required parameter: {param.name}"
            
            if param.name in arguments:
                value = arguments[param.name]
                
                # Type validation (basic)
                if param.type == "string" and not isinstance(value, str):
                    return f"Parameter {param.name} must be a string"
                elif param.type == "integer" and not isinstance(value, int):
                    return f"Parameter {param.name} must be an integer"
                elif param.type == "number" and not isinstance(value, (int, float)):
                    return f"Parameter {param.name} must be a number"
                elif param.type == "boolean" and not isinstance(value, bool):
                    return f"Parameter {param.name} must be a boolean"
                
                # Enum validation
                if param.enum and value not in param.enum:
                    return f"Parameter {param.name} must be one of: {param.enum}"
        
        # Check for unknown parameters
        valid_names = {p.name for p in tool.parameters}
        for name in arguments:
            if name not in valid_names:
                return f"Unknown parameter: {name}"
        
        return None
    
    def _check_rate_limit(self, tool: ToolDefinition) -> bool:
        """Check if tool call is within rate limit."""
        if tool.rate_limit is None:
            return True
        
        now = datetime.now()
        key = tool.name
        
        if key not in self._rate_limit_tracker:
            self._rate_limit_tracker[key] = []
        
        # Clean old entries (older than 1 minute)
        self._rate_limit_tracker[key] = [
            t for t in self._rate_limit_tracker[key]
            if (now - t).total_seconds() < 60
        ]
        
        if len(self._rate_limit_tracker[key]) >= tool.rate_limit:
            return False
        
        self._rate_limit_tracker[key].append(now)
        return True
    
    # =========================================================================
    # Schema Generation
    # =========================================================================
    
    def get_schema(self, tool_name: str) -> Optional[dict]:
        """Get OpenAI schema for a single tool."""
        if tool_name in self._tools:
            return self._tools[tool_name].to_openai_schema()
        return None
    
    def get_all_schemas(self, category: Optional[ToolCategory] = None) -> List[dict]:
        """Get OpenAI schemas for all (or filtered) tools."""
        tools = self._tools.values()
        
        if category:
            tools = [t for t in tools if t.category == category]
        
        return [t.to_openai_schema() for t in tools if t.enabled]
    
    # =========================================================================
    # Utility Methods
    # =========================================================================
    
    def list_tools(self) -> List[str]:
        """List all registered tool names."""
        return list(self._tools.keys())
    
    def get_tool(self, name: str) -> Optional[ToolDefinition]:
        """Get a tool definition by name."""
        return self._tools.get(name)
    
    def enable_tool(self, name: str):
        """Enable a tool."""
        if name in self._tools:
            self._tools[name].enabled = True
    
    def disable_tool(self, name: str):
        """Disable a tool."""
        if name in self._tools:
            self._tools[name].enabled = False
    
    def add_execution_hook(self, hook: Callable):
        """Add a hook called after each execution."""
        self._execution_hooks.append(hook)
    
    def get_metrics(self) -> Dict[str, Dict[str, Any]]:
        """Get execution metrics for all tools."""
        return {
            name: {
                "call_count": tool.call_count,
                "error_count": tool.error_count,
                "error_rate": tool.error_count / tool.call_count if tool.call_count > 0 else 0,
                "avg_execution_time_ms": tool.avg_execution_time * 1000
            }
            for name, tool in self._tools.items()
        }


# =============================================================================
# 4. Example Tools
# =============================================================================

# Create a global registry
registry = ToolRegistry()


@registry.register(
    name="search_web",
    description="Search the web for information",
    category=ToolCategory.SEARCH,
    rate_limit=10
)
def search_web(query: str, limit: int = 5) -> List[Dict[str, str]]:
    """Search the web for information.
    
    Args:
        query: The search query
        limit: Maximum number of results
        
    Returns:
        List of search results with title and url
    """
    # Mock implementation
    return [
        {"title": f"Result {i} for {query}", "url": f"https://example.com/{i}"}
        for i in range(limit)
    ]


@registry.register(
    name="calculate",
    description="Perform mathematical calculations",
    category=ToolCategory.CALCULATION
)
def calculate(expression: str) -> Union[int, float]:
    """Safely evaluate a mathematical expression.
    
    Args:
        expression: Mathematical expression to evaluate
        
    Returns:
        Result of the calculation
    """
    # Safe evaluation (only math operations)
    allowed_chars = set("0123456789+-*/().^ ")
    if not all(c in allowed_chars for c in expression):
        raise ValueError("Invalid characters in expression")
    
    # Replace ^ with ** for power
    expression = expression.replace("^", "**")
    
    return eval(expression)


@registry.register(
    name="get_weather",
    description="Get current weather for a location",
    category=ToolCategory.DATA,
    timeout=10.0
)
def get_weather(location: str, units: str = "celsius") -> Dict[str, Any]:
    """Get weather information for a location.
    
    Args:
        location: City name or coordinates
        units: Temperature units (celsius or fahrenheit)
        
    Returns:
        Weather data including temperature and conditions
    """
    # Mock implementation
    return {
        "location": location,
        "temperature": 22 if units == "celsius" else 72,
        "units": units,
        "condition": "sunny",
        "humidity": 45
    }


# =============================================================================
# 5. Demo
# =============================================================================

def main():
    print("=" * 60)
    print("TOOL REGISTRY SOLUTION")
    print("=" * 60)
    
    # Show registered tools
    print("\n📌 REGISTERED TOOLS:")
    print("-" * 40)
    for name in registry.list_tools():
        tool = registry.get_tool(name)
        print(f"  • {name} ({tool.category.value})")
        print(f"    {tool.description}")
    
    # Show schema generation
    print("\n📌 OPENAI SCHEMA (search_web):")
    print("-" * 40)
    schema = registry.get_schema("search_web")
    print(json.dumps(schema, indent=2))
    
    # Demo execution
    print("\n📌 TOOL EXECUTION:")
    print("-" * 40)
    
    # Successful execution
    result = registry.execute("calculate", {"expression": "2 + 2 * 3"})
    print(f"calculate('2 + 2 * 3'): {result.result} (success: {result.success})")
    
    result = registry.execute("search_web", {"query": "AI agents", "limit": 3})
    print(f"search_web('AI agents'): {len(result.result)} results")
    
    # Error handling
    result = registry.execute("calculate", {"expression": "import os"})
    print(f"calculate('import os'): {result.error}")
    
    # Missing parameter
    result = registry.execute("search_web", {})
    print(f"search_web(): {result.error}")
    
    # Show metrics
    print("\n📌 EXECUTION METRICS:")
    print("-" * 40)
    print(json.dumps(registry.get_metrics(), indent=2))
    
    # Show all schemas
    print("\n📌 ALL TOOL SCHEMAS:")
    print("-" * 40)
    all_schemas = registry.get_all_schemas()
    print(f"Total tools: {len(all_schemas)}")
    for schema in all_schemas:
        print(f"  • {schema['function']['name']}")


if __name__ == "__main__":
    main()
