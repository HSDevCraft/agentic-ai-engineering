# PydanticAI: Type-Safe Agents

## What is PydanticAI?

PydanticAI is an agent framework built by the Pydantic team that makes **type safety and structured outputs** first-class citizens. Every input, output, and tool interaction is validated using Pydantic models.

Core philosophy: **if it runs, it's correct** — runtime type errors are impossible because the framework validates everything at entry and exit points.

```
LangChain/LangGraph: flexible, string-heavy, runtime errors possible
CrewAI: role-based, high-level, string outputs by default
PydanticAI: type-safe, validated, IDE autocomplete everywhere
```

---

## 1. Why Type Safety Matters for Agents

### Without Type Safety

```python
# Agent returns a dict — structure unknown until runtime
result = agent.run("Analyse this data")
revenue = result["revenue"]           # KeyError if key is wrong
print(f"Revenue: {revenue:.2f}")      # TypeError if revenue is a string
```

### With PydanticAI

```python
class AnalysisResult(BaseModel):
    revenue: float
    revenue_change_pct: float
    top_products: List[str]
    recommendation: str

result: AnalysisResult = await agent.run("Analyse this data")
print(f"Revenue: {result.revenue:.2f}")  # Guaranteed to be float
print(result.top_products[0])            # Guaranteed to be List[str]
```

Type errors are caught at definition time (by your IDE), not at runtime.

---

## 2. Core Concepts

### 2.1 The Agent

```python
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIModel

# Simple agent with structured output
agent = Agent(
    model=OpenAIModel("gpt-4o"),
    result_type=str,          # Simple string output
    system_prompt="You are a helpful assistant."
)

result = await agent.run("What is 2 + 2?")
print(result.data)  # "4"
```

### 2.2 Structured Output

```python
from pydantic import BaseModel, Field
from typing import List

class WeatherReport(BaseModel):
    city: str
    temperature_celsius: float = Field(ge=-100, le=100)
    conditions: str
    recommendations: List[str]
    confidence: float = Field(ge=0.0, le=1.0)

weather_agent = Agent(
    model=OpenAIModel("gpt-4o"),
    result_type=WeatherReport,
    system_prompt="You provide weather analysis."
)

result = await weather_agent.run("Analyse weather in Tokyo today")
report: WeatherReport = result.data

print(report.temperature_celsius)  # Always a float
print(report.confidence)           # Always 0.0-1.0 (validated)
```

### 2.3 System Prompts

PydanticAI supports both static and dynamic system prompts:

```python
# Static system prompt
agent = Agent(
    model=OpenAIModel("gpt-4o"),
    system_prompt="You are a concise technical writer."
)

# Dynamic system prompt (computed at runtime)
@agent.system_prompt
async def dynamic_prompt(ctx: RunContext[UserContext]) -> str:
    user = ctx.deps.user  # Access dependencies
    return f"""You are assisting {user.name}.
    Their preferred language is {user.language}.
    Their expertise level is {user.expertise}."""
```

---

## 3. Dependency Injection

PydanticAI's most powerful feature: inject external dependencies (database connections, API clients, user context) into agents and tools in a type-safe way.

```python
from dataclasses import dataclass
from pydantic_ai import Agent, RunContext

@dataclass
class AppContext:
    db: DatabaseConnection
    user_id: str
    api_client: ExternalAPIClient
    logger: Logger

# Agent declares its dependency type
agent = Agent(
    model=OpenAIModel("gpt-4o"),
    deps_type=AppContext,    # Type annotation for dependencies
    result_type=str
)

# Tools receive dependencies through RunContext
@agent.tool
async def get_user_orders(ctx: RunContext[AppContext]) -> str:
    """Get orders for the current user."""
    db = ctx.deps.db           # Fully typed, IDE autocomplete works
    user_id = ctx.deps.user_id
    
    orders = await db.query(
        "SELECT * FROM orders WHERE user_id = ?", user_id
    )
    return format_orders(orders)

# Provide dependencies at runtime
context = AppContext(
    db=await create_db_connection(),
    user_id="user_123",
    api_client=ExternalAPIClient(api_key=os.getenv("API_KEY")),
    logger=get_logger()
)

result = await agent.run("Show me my recent orders", deps=context)
```

**Why dependency injection is critical for testing:**

```python
# In tests, inject mock dependencies
mock_context = AppContext(
    db=MockDatabase({"orders": test_data}),  # No real DB needed
    user_id="test_user",
    api_client=MockAPIClient(),
    logger=NullLogger()
)

result = await agent.run("Show my orders", deps=mock_context)
assert "Test Order" in result.data
```

---

## 4. Tools with Validation

Every tool's input and output is automatically validated:

```python
@agent.tool
async def search_products(
    ctx: RunContext[AppContext],
    query: str,
    max_results: int = 10,
    min_price: float = 0.0,
    max_price: float = 10000.0
) -> List[Product]:
    """Search products by keyword and price range."""
    # Types are validated before this function is called
    # If LLM passes wrong types, PydanticAI raises an error automatically
    
    products = await ctx.deps.db.search(query, min_price, max_price, max_results)
    return [Product(**p) for p in products]

# Product is a Pydantic model — output is validated too
class Product(BaseModel):
    id: str
    name: str
    price: float = Field(ge=0)
    in_stock: bool
```

---

## 5. Multi-Turn Conversations

PydanticAI supports stateful conversations with message history:

```python
agent = Agent(model=OpenAIModel("gpt-4o"), result_type=str)

# First turn
result1 = await agent.run("My name is Alice")
print(result1.data)  # "Hello Alice! How can I help?"

# Pass message history for continuity
result2 = await agent.run(
    "What's my name?",
    message_history=result1.new_messages()  # Includes previous exchange
)
print(result2.data)  # "Your name is Alice"
```

---

## 6. Streaming

PydanticAI supports streaming for long responses:

```python
async with agent.run_stream("Write a detailed report on...") as response:
    async for chunk in response.stream_text():
        print(chunk, end="", flush=True)  # Stream text as it arrives

# For structured output, stream until complete
async with agent.run_stream("Analyse this", result_type=AnalysisReport) as response:
    result = await response.get_data()   # Wait for complete validated result
    print(result.summary)
```

---

## 7. Error Handling and Retries

PydanticAI has built-in retry logic for tool errors and model validation failures:

```python
from pydantic_ai import ModelRetry

@agent.tool
async def get_exchange_rate(
    ctx: RunContext[AppContext],
    from_currency: str,
    to_currency: str
) -> float:
    """Get exchange rate between two currencies."""
    try:
        rate = await ctx.deps.api_client.get_rate(from_currency, to_currency)
        if rate <= 0:
            raise ModelRetry(f"Invalid rate {rate}. Please try with valid currencies.")
        return rate
    except APIError as e:
        raise ModelRetry(f"API error: {e}. Try again.")

# ModelRetry tells PydanticAI to retry the entire agent run
# with the error message added to the conversation
```

---

## 8. Testing Agents

PydanticAI is designed with testing in mind:

```python
import pytest
from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel

# TestModel returns deterministic outputs without API calls
def test_order_lookup():
    agent = Agent(
        model=TestModel(),       # No API key needed
        result_type=OrderSummary,
        deps_type=AppContext
    )
    
    mock_deps = AppContext(db=MockDB(), user_id="test")
    result = agent.run_sync("Show my orders", deps=mock_deps)
    
    assert isinstance(result.data, OrderSummary)
    assert result.data.user_id == "test"
```

---

## 9. PydanticAI vs Other Frameworks

| Feature | PydanticAI | LangGraph | CrewAI |
|---------|-----------|-----------|--------|
| **Type safety** | ✅ First-class | ❌ Minimal | ❌ Minimal |
| **Structured output** | ✅ Validated | Manual | Manual |
| **Dependency injection** | ✅ Built-in | ❌ None | ❌ None |
| **Testing support** | ✅ TestModel | Partial | Partial |
| **Multi-agent** | Planned | ✅ Full | ✅ Full |
| **Persistence** | ❌ Limited | ✅ First-class | ❌ Limited |
| **Learning curve** | Low-Medium | Medium-High | Low |

---

## 10. Interview Questions

**Q: What is dependency injection in PydanticAI and why does it matter?**
A: Dependency injection allows you to pass external resources (database connections, API clients, user context) into agents and tools in a type-safe way through `RunContext[YourDepsType]`. It matters because it separates concerns (agent logic from infrastructure setup), enables easy testing (inject mock dependencies without touching production code), and makes dependencies explicit and type-checked.

**Q: How does PydanticAI validate structured outputs?**
A: You specify `result_type=YourPydanticModel` when creating the agent. PydanticAI configures the LLM to produce JSON matching the model's schema, then validates the JSON against the Pydantic model before returning it. If validation fails, it retries the LLM call with an error message explaining what was wrong.

**Q: When would you choose PydanticAI over LangGraph?**
A: PydanticAI is the best choice when your primary concern is type safety, structured outputs, and testability — especially for data extraction, API backends, and any system that needs to integrate with typed Python codebases. LangGraph is better when you need complex state machines, checkpointing, or fine-grained control over execution flow.
