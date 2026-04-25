# CrewAI: Role-Based Multi-Agent Collaboration

## What is CrewAI?

CrewAI is a framework for orchestrating **role-playing, autonomous AI agents** that collaborate as a team (a "crew") to complete complex tasks. The central abstraction is that each agent has:
- A **role** (what they are)
- A **goal** (what they're trying to achieve)
- A **backstory** (context that shapes behaviour)
- **Tools** (what they can do)

This role-based approach produces more focused, higher-quality outputs because each agent specialises rather than trying to do everything.

---

## 1. Core Abstractions

### 1.1 Agent

An `Agent` is an autonomous entity with a defined role and capabilities.

```python
from crewai import Agent
from langchain_openai import ChatOpenAI

researcher = Agent(
    role="Senior Research Analyst",
    goal="Uncover cutting-edge developments and synthesise findings into clear insights",
    backstory="""You are an expert at finding and analysing information. 
    You have a PhD in information science and 15 years of research experience.
    You're known for your ability to find obscure but relevant sources.""",
    
    tools=[web_search_tool, arxiv_tool, wikipedia_tool],
    llm=ChatOpenAI(model="gpt-4o"),
    
    verbose=True,        # Print agent's reasoning
    max_iter=15,         # Maximum reasoning steps
    allow_delegation=True,  # Can assign work to other agents
    memory=True          # Remember previous interactions
)
```

**How backstory affects output:** The backstory is injected into the system prompt. An agent with "15 years of research experience" produces more nuanced, citation-rich analysis than one with "you are a helpful assistant."

### 1.2 Task

A `Task` is a specific assignment for an agent, with expected output format.

```python
from crewai import Task

research_task = Task(
    description="""Research the latest advancements in quantum computing for 2024.
    Focus on:
    1. Major breakthroughs announced this year
    2. Key players (companies and researchers)
    3. Practical applications emerging
    4. Timeline predictions for quantum advantage
    
    Use multiple sources and cross-reference findings.""",
    
    expected_output="""A comprehensive research report with:
    - Executive summary (3-5 sentences)
    - Key findings (bullet points, with sources)
    - Analysis section (300-500 words)
    - Timeline table
    All claims must be backed by at least one source.""",
    
    agent=researcher,      # Which agent handles this
    output_file="research.md",  # Save output to file
    
    # Can reference another task's output
    context=[market_analysis_task],  # Use previous task's output as context
    
    # Human feedback loop
    human_input=False      # Set True to pause for human review
)
```

### 1.3 Crew

A `Crew` orchestrates agents and tasks as a coordinated team.

```python
from crewai import Crew, Process

crew = Crew(
    agents=[researcher, analyst, writer],
    tasks=[research_task, analysis_task, writing_task],
    
    process=Process.sequential,  # Tasks run in order
    # process=Process.hierarchical,  # Manager agent delegates
    
    verbose=2,           # 0=silent, 1=key events, 2=all reasoning
    memory=True,         # Share memory across agents
    cache=True,          # Cache tool results
    
    manager_llm=ChatOpenAI(model="gpt-4o"),  # For hierarchical process
    
    max_rpm=30  # Max API requests per minute
)

result = crew.kickoff()
```

---

## 2. Process Types

### Sequential Process (Default)

Tasks run one after another. Each task can reference previous task outputs.

```
Task 1 (Research) → output1
      ↓
Task 2 (Analysis) ← context: output1 → output2
      ↓
Task 3 (Writing)  ← context: output1, output2 → final_output
```

**Best for:** Workflows where each step builds on previous steps (research → analyse → write).

### Hierarchical Process

A manager agent reads all tasks and decides which agent to delegate to and in what order.

```
MANAGER AGENT (gpt-4o)
  "I'll first have the researcher gather data..."
  ↓ delegates
RESEARCHER: performs research
  ↓ returns to manager
MANAGER: "Now I'll have the analyst interpret..."
  ↓ delegates
ANALYST: performs analysis
  ↓ returns to manager
MANAGER: synthesises and completes task
```

**Best for:** Complex tasks where the optimal execution order isn't known upfront.

---

## 3. Tools in CrewAI

CrewAI tools can be LangChain tools or custom tools.

### Using LangChain Tools

```python
from langchain_community.tools import DuckDuckGoSearchRun, WikipediaQueryRun

search_tool = DuckDuckGoSearchRun()
wiki_tool = WikipediaQueryRun()

analyst = Agent(
    role="Data Analyst",
    tools=[search_tool, wiki_tool],
    ...
)
```

### Custom CrewAI Tools

```python
from crewai_tools import BaseTool
from pydantic import BaseModel, Field

class StockPriceInput(BaseModel):
    ticker: str = Field(description="Stock ticker symbol (e.g., AAPL)")
    currency: str = Field(default="USD", description="Currency for the price")

class StockPriceTool(BaseTool):
    name: str = "get_stock_price"
    description: str = "Get the current stock price for a given ticker symbol"
    args_schema: type[BaseModel] = StockPriceInput
    
    def _run(self, ticker: str, currency: str = "USD") -> str:
        # Your implementation here
        price = fetch_stock_price(ticker)
        return f"{ticker}: {price} {currency}"

stock_tool = StockPriceTool()
```

### Tool Sharing Between Agents

```python
# Tools can be shared across agents
shared_search = DuckDuckGoSearchRun()

researcher = Agent(role="Researcher", tools=[shared_search, arxiv_tool])
fact_checker = Agent(role="Fact Checker", tools=[shared_search, wiki_tool])
```

---

## 4. Memory in CrewAI

CrewAI has multiple memory systems:

### Short-Term Memory
Within-session context. Each agent remembers recent interactions in the current crew run.

### Long-Term Memory
Persisted to a local database (ChromaDB). Crews learn from past runs.

```python
crew = Crew(
    agents=[...],
    tasks=[...],
    memory=True,       # Enables all memory types
    embedder={         # Configure embedding model for memory
        "provider": "openai",
        "config": {"model": "text-embedding-3-small"}
    }
)
```

### Entity Memory
Automatically extracts and remembers information about named entities (people, companies, concepts) encountered during the run.

---

## 5. Agent Communication

In CrewAI, agents communicate through:

### Context Passing (Explicit)
```python
analysis_task = Task(
    description="Analyse the research findings",
    context=[research_task],  # Gets research_task.output as context
    agent=analyst
)
```

### Delegation (When allow_delegation=True)
An agent can say "I need help with this subtask" and CrewAI routes to the most appropriate agent.

```python
# If researcher hits a math problem, it can delegate to:
mathematician = Agent(
    role="Data Scientist",
    goal="Perform statistical analysis and calculations",
    allow_delegation=False  # Can't further delegate
)
```

---

## 6. Output Handling

### Pydantic Structured Output
```python
from pydantic import BaseModel
from typing import List

class ResearchReport(BaseModel):
    title: str
    summary: str
    key_findings: List[str]
    sources: List[str]
    confidence_score: float

research_task = Task(
    description="Research quantum computing",
    output_pydantic=ResearchReport,  # Enforce structured output
    agent=researcher
)

result = crew.kickoff()
report: ResearchReport = result.pydantic  # Typed output
print(report.confidence_score)
```

---

## 7. CrewAI vs LangGraph

| Aspect | CrewAI | LangGraph |
|--------|--------|-----------|
| **Abstraction level** | High (roles, tasks, crews) | Low (nodes, edges, state) |
| **Learning curve** | Gentle | Steeper |
| **Flexibility** | Opinionated | Very flexible |
| **Persistence** | Limited | First-class checkpointing |
| **Human-in-loop** | `human_input=True` | `interrupt_before/after` |
| **Visualisation** | None built-in | Mermaid graph |
| **Best for** | Role-based collaboration | Complex state machines |
| **Debugging** | Verbose logs | State inspection + replay |

---

## 8. Interview Questions

**Q: What is the purpose of the backstory in a CrewAI agent?**
A: The backstory is injected into the agent's system prompt. It creates a persona that shapes behaviour — an agent with a "PhD in economics" backstory produces more rigorous financial analysis than one without. It's a form of prompt engineering that shifts the agent's output distribution toward domain-expert behaviour.

**Q: When would you choose CrewAI over LangGraph?**
A: CrewAI is better for role-based collaboration workflows where the value comes from agents with distinct expertise working together (research team, writing team, analysis team). LangGraph is better for complex state machines that need persistence, conditional routing, human-in-the-loop at specific steps, or tight control over execution flow. CrewAI's higher-level abstraction trades flexibility for ease of use.

**Q: What happens if one agent in a sequential process fails?**
A: In sequential mode, task failure stops the crew. The calling code should wrap `crew.kickoff()` in try/except. For production, configure retry logic at the task level or switch to hierarchical mode where the manager can recover from agent failures by reassigning tasks.
