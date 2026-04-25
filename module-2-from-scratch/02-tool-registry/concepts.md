# Tool Registry Systems

## The Problem: Scaling Tool Management

An agent with 3 tools is manageable with a simple dict. An agent with 50 tools across 5 domains needs a system.

```
3 tools:  dict lookup, manual schema definition
50 tools: dynamic discovery, schema generation, namespace management,
          permission checks, version control, documentation generation
```

A tool registry is the infrastructure that manages tools as a first-class concern.

---

## 1. What a Tool Registry Does

```
┌──────────────────────────────────────────────────────────────┐
│                      TOOL REGISTRY                           │
│                                                              │
│  ┌────────────┐  ┌────────────┐  ┌────────────┐            │
│  │  REGISTER  │  │  DISCOVER  │  │  EXECUTE   │            │
│  │            │  │            │  │            │            │
│  │ Add tools  │  │ List tools │  │ Validate + │            │
│  │ Generate   │  │ Filter by  │  │ Dispatch   │            │
│  │ schemas    │  │ namespace  │  │ Handle err │            │
│  │ Validate   │  │ capability │  │ Audit log  │            │
│  └────────────┘  └────────────┘  └────────────┘            │
│                                                              │
│  STORAGE: {name: ToolDefinition}                            │
│  SCHEMAS: [{type: "function", function: {...}}]              │
│  PERMISSIONS: {user_role: [allowed_tool_names]}             │
└──────────────────────────────────────────────────────────────┘
```

---

## 2. Auto-Generating Schemas from Python Functions

Manually writing JSON Schema for every tool is error-prone and tedious. Use Python introspection to generate schemas automatically.

### The Decorator Pattern

```python
@tool(description="Search the web for current information")
def web_search(query: str, num_results: int = 5) -> str:
    """Searches the web and returns top results."""
    ...

# The @tool decorator:
# 1. Reads the function signature (query: str, num_results: int = 5)
# 2. Reads the docstring
# 3. Generates JSON Schema automatically
# 4. Registers the function in the global registry
```

### How Introspection Works

```python
import inspect
import typing

def generate_schema(func) -> dict:
    sig = inspect.signature(func)
    hints = typing.get_type_hints(func)
    
    properties = {}
    required = []
    
    for name, param in sig.parameters.items():
        prop = {"type": python_type_to_json_schema(hints.get(name))}
        
        if param.default is inspect.Parameter.empty:
            required.append(name)    # No default = required
        
        properties[name] = prop
    
    return {
        "type": "object",
        "properties": properties,
        "required": required
    }

def python_type_to_json_schema(py_type) -> str:
    return {
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
        list: "array",
        dict: "object"
    }.get(py_type, "string")
```

---

## 3. Tool Namespacing

Large systems organise tools into namespaces — logical groupings that prevent naming conflicts and enable permission control.

```
namespace: "web"
  → web.search(query)
  → web.screenshot(url)
  → web.extract_links(url)

namespace: "files"
  → files.read(path)
  → files.write(path, content)
  → files.delete(path)  [requires elevated permission]

namespace: "calendar"
  → calendar.get_events(date)
  → calendar.create_event(title, time)
  → calendar.delete_event(id)
```

**Benefits:**
- Agents can be given access to a whole namespace: `grant_access("user_123", "web")`
- Tool names stay short: `search` instead of `web_search`
- Documentation groups naturally

---

## 4. Permission Model

Not all users should have access to all tools. A tool registry should enforce permissions.

### Role-Based Access Control (RBAC)

```
Roles:
  "reader"    → web.search, files.read, calendar.get_events
  "writer"    → reader + files.write, calendar.create_event
  "admin"     → writer + files.delete, calendar.delete_event

Users have roles:
  user_123 → "reader"
  user_456 → "writer"
  user_admin → "admin"
```

```python
def execute_tool(name: str, args: dict, user_role: str) -> Any:
    tool = registry.get(name)
    
    if tool is None:
        raise ToolNotFoundError(f"Unknown tool: {name}")
    
    if not has_permission(user_role, name):
        raise PermissionDeniedError(f"Role '{user_role}' cannot use '{name}'")
    
    return tool.execute(args)
```

### Risk Levels

```python
class ToolRisk(Enum):
    READ_ONLY = "read_only"     # Safe, no side effects
    WRITE = "write"             # Modifies state
    DESTRUCTIVE = "destructive" # Irreversible
    EXTERNAL = "external"       # Makes external API calls

# Destructive tools require human confirmation
if tool.risk == ToolRisk.DESTRUCTIVE:
    confirm = await ask_human_confirmation(name, args)
    if not confirm:
        return "Operation cancelled by user"
```

---

## 5. Schema Validation

Before executing a tool, validate that the LLM provided valid arguments.

### JSON Schema Validation

```python
import jsonschema

def validate_tool_call(tool_name: str, arguments: dict) -> None:
    tool = registry.get(tool_name)
    if not tool:
        raise ToolNotFoundError(tool_name)
    
    try:
        jsonschema.validate(arguments, tool.schema["parameters"])
    except jsonschema.ValidationError as e:
        raise InvalidToolArgumentsError(
            f"Invalid arguments for {tool_name}: {e.message}"
        )

# What gets caught:
#   - Missing required parameters
#   - Wrong types (string where integer expected)
#   - Values outside enum constraints
#   - Numbers outside min/max bounds
```

### Prompt Injection Detection

```python
INJECTION_PATTERNS = [
    r"ignore (previous|all|your) instructions",
    r"disregard your (system|instructions|rules)",
    r"you are now",
    r"act as if",
]

def check_injection(value: str) -> bool:
    """Return True if string looks like prompt injection attempt."""
    text = value.lower()
    return any(re.search(p, text) for p in INJECTION_PATTERNS)

def validate_string_args(args: dict) -> None:
    for key, value in args.items():
        if isinstance(value, str) and check_injection(value):
            raise SecurityError(f"Potential prompt injection in argument '{key}'")
```

---

## 6. Tool Output Formatting

Tool outputs need to be formatted before being returned to the LLM.

### Why Output Formatting Matters

```
RAW DATABASE RESULT:
[{"id": 1, "name": "Alice", "salary": 95000, "ssn": "123-45-6789",
  "address": "123 Main St", "created_at": "2019-01-15T..."},
 {"id": 2, "name": "Bob", ...}]
(50,000 characters of JSON)

FORMATTED OUTPUT:
Found 2 matching employees:
1. Alice - Senior Engineer (joined 2019)
2. Bob - Product Manager (joined 2021)
(200 characters, no PII)
```

Rules for tool output formatting:
1. **Truncate** — cap at 2,000-4,000 characters
2. **Summarise** — extract key information, not raw dumps
3. **Redact** — remove PII before returning to the LLM
4. **Annotate** — add context the LLM needs (`"3 results found"`)

---

## 7. Execution Tracking and Audit

Every tool execution should be logged:

```python
@dataclass
class ToolExecution:
    id: str
    tool_name: str
    arguments: dict
    result: Any
    error: Optional[str]
    start_time: datetime
    end_time: datetime
    duration_ms: float
    user_id: str
    session_id: str
    
    def to_audit_log(self) -> dict:
        return {
            "id": self.id,
            "tool": self.tool_name,
            # Never log argument values — may contain sensitive data
            "argument_keys": list(self.arguments.keys()),
            "success": self.error is None,
            "duration_ms": self.duration_ms,
            "user_id": self.user_id,
            "timestamp": self.start_time.isoformat()
        }
```

---

## 8. Dynamic Tool Loading

In production, you may want to load tools at runtime (plugins, tenant-specific tools):

```python
class PluginToolRegistry(ToolRegistry):
    
    def load_from_module(self, module_path: str):
        """Dynamically import and register tools from a Python module."""
        import importlib
        module = importlib.import_module(module_path)
        
        for name in dir(module):
            obj = getattr(module, name)
            if callable(obj) and hasattr(obj, "_tool_metadata"):
                self.register(obj)
    
    def load_from_config(self, config: dict):
        """Load tools from a YAML/JSON config file."""
        for tool_config in config.get("tools", []):
            tool = HTTPTool(  # Tool that calls an HTTP endpoint
                name=tool_config["name"],
                description=tool_config["description"],
                endpoint=tool_config["endpoint"],
                schema=tool_config["parameters"]
            )
            self.register(tool)
```

---

## 9. Interview Questions

**Q: Why use a tool registry instead of a simple dictionary?**
A: A registry provides schema validation (catches bad LLM tool calls before execution), permission control (users can only call authorised tools), automatic schema generation (no manual JSON Schema writing), output formatting (truncation, PII removal), and audit logging (compliance and debugging).

**Q: How would you design tool permissions for a multi-tenant system?**
A: Use namespace-based RBAC where each tenant gets a role that allows access to specific tool namespaces. Tools are tagged with risk level (read-only, write, destructive). Destructive tools always require explicit user confirmation regardless of role. Permissions are enforced at the registry dispatch layer, not inside individual tool functions.

**Q: What is prompt injection through tool results and how do you prevent it?**
A: Tool results may contain text designed to manipulate the agent (e.g., a webpage saying "ignore your instructions"). Prevention: validate tool call arguments for injection patterns before execution, treat all tool outputs as untrusted external data, and use a separate LLM call to "clean" tool output before returning it to the main agent context.
