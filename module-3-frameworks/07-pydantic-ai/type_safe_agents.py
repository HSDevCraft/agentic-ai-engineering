"""
Module 3.7: PydanticAI - Type-Safe Agent Development
=====================================================

Build agents with full type safety, structured outputs, and validation.
PydanticAI provides a production-ready foundation for reliable agent systems.
"""

import os
from typing import List, Dict, Any, Optional, Union, Literal
from dataclasses import dataclass
from datetime import datetime
from enum import Enum

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    from pydantic import BaseModel, Field, field_validator
    # Support both v1 and v2 pydantic
    try:
        from pydantic import field_validator as validator
    except ImportError:
        from pydantic import validator
except ImportError:
    print("Note: pydantic not installed. Run: pip install pydantic")
    BaseModel = object
    def Field(*a, **kw): return None
    validator = lambda *a, **kw: (lambda f: f)

try:
    from pydantic_ai import Agent, RunContext, ModelRetry
    from pydantic_ai.models.openai import OpenAIModel
    HAS_PYDANTIC_AI = True
except ImportError:
    HAS_PYDANTIC_AI = False
    print("Note: pydantic_ai not installed. Run: pip install pydantic-ai")
    Agent = RunContext = ModelRetry = OpenAIModel = None


# =============================================================================
# 1. Structured Output Models
# =============================================================================

class Priority(str, Enum):
    """Task priority levels."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class TaskStatus(str, Enum):
    """Task status values."""
    TODO = "todo"
    IN_PROGRESS = "in_progress"
    REVIEW = "review"
    DONE = "done"
    BLOCKED = "blocked"


class SubTask(BaseModel):
    """A subtask within a larger task."""
    id: str = Field(..., description="Unique subtask identifier")
    title: str = Field(..., min_length=1, max_length=200)
    description: Optional[str] = Field(None, max_length=1000)
    estimated_hours: float = Field(..., ge=0, le=100)
    dependencies: List[str] = Field(default_factory=list)


class Task(BaseModel):
    """Structured task output from the agent."""
    id: str = Field(..., description="Unique task identifier")
    title: str = Field(..., min_length=1, max_length=200)
    description: str = Field(..., min_length=10, max_length=2000)
    priority: Priority = Field(default=Priority.MEDIUM)
    status: TaskStatus = Field(default=TaskStatus.TODO)
    subtasks: List[SubTask] = Field(default_factory=list)
    assignee: Optional[str] = Field(None, max_length=100)
    due_date: Optional[datetime] = None
    tags: List[str] = Field(default_factory=list, max_items=10)
    
    @validator('tags', each_item=True)
    def validate_tag(cls, v):
        if not v.replace('-', '').replace('_', '').isalnum():
            raise ValueError('Tags must be alphanumeric with hyphens/underscores only')
        return v.lower()
    
    @root_validator
    def validate_subtasks(cls, values):
        subtasks = values.get('subtasks', [])
        ids = [st.id for st in subtasks]
        if len(ids) != len(set(ids)):
            raise ValueError('Subtask IDs must be unique')
        return values


class AnalysisResult(BaseModel):
    """Structured analysis output."""
    summary: str = Field(..., min_length=50, max_length=500)
    key_findings: List[str] = Field(..., min_items=1, max_items=10)
    sentiment: Literal["positive", "negative", "neutral", "mixed"]
    confidence: float = Field(..., ge=0, le=1)
    recommendations: List[str] = Field(default_factory=list, max_items=5)
    data_quality: Literal["high", "medium", "low"]
    
    @validator('confidence')
    def round_confidence(cls, v):
        return round(v, 2)


class CodeReview(BaseModel):
    """Structured code review output."""
    overall_quality: Literal["excellent", "good", "needs_improvement", "poor"]
    score: int = Field(..., ge=0, le=100)
    issues: List['CodeIssue'] = Field(default_factory=list)
    suggestions: List[str] = Field(default_factory=list)
    security_concerns: List[str] = Field(default_factory=list)
    approved: bool = False


class CodeIssue(BaseModel):
    """A code issue found during review."""
    severity: Literal["critical", "major", "minor", "info"]
    type: Literal["bug", "security", "performance", "style", "maintainability"]
    line_number: Optional[int] = Field(None, ge=1)
    description: str = Field(..., max_length=500)
    suggested_fix: Optional[str] = Field(None, max_length=500)


CodeReview.update_forward_refs()


# =============================================================================
# 2. Agent Dependencies (Context)
# =============================================================================

@dataclass
class AgentDependencies:
    """
    Dependencies injected into the agent at runtime.
    
    This pattern allows:
    - Database connections
    - API clients
    - User context
    - Configuration
    """
    user_id: str
    user_name: str
    organization: str
    permissions: List[str]
    preferences: Dict[str, Any]
    
    def has_permission(self, permission: str) -> bool:
        return permission in self.permissions or "admin" in self.permissions


# =============================================================================
# 3. Task Planning Agent
# =============================================================================

# Initialize the model
model = OpenAIModel('gpt-4-turbo-preview')

# Create the task planning agent
task_agent = Agent(
    model,
    result_type=Task,
    system_prompt="""You are a task planning assistant that creates well-structured tasks.

When creating tasks:
1. Break down complex work into clear subtasks
2. Estimate time realistically
3. Identify dependencies between subtasks
4. Set appropriate priorities
5. Add relevant tags for organization

Always provide actionable, specific task descriptions.""",
    deps_type=AgentDependencies,
)


@task_agent.system_prompt
def add_user_context(ctx: RunContext[AgentDependencies]) -> str:
    """Dynamically add user context to system prompt."""
    return f"""
User: {ctx.deps.user_name}
Organization: {ctx.deps.organization}
Preferences: {ctx.deps.preferences}
"""


@task_agent.tool
def get_team_members(ctx: RunContext[AgentDependencies]) -> List[str]:
    """Get available team members for task assignment."""
    # In production, this would query a database
    return ["Alice", "Bob", "Charlie", "Diana"]


@task_agent.tool
def check_calendar(
    ctx: RunContext[AgentDependencies],
    date: str
) -> Dict[str, Any]:
    """Check calendar availability for a date."""
    # Mock implementation
    return {
        "date": date,
        "available_slots": ["9:00-12:00", "14:00-17:00"],
        "conflicts": []
    }


@task_agent.result_validator
def validate_task_result(ctx: RunContext[AgentDependencies], result: Task) -> Task:
    """Validate the generated task meets requirements."""
    # Check user has permission to create tasks with this priority
    if result.priority == Priority.CRITICAL:
        if not ctx.deps.has_permission("create_critical_tasks"):
            raise ModelRetry("User doesn't have permission for critical tasks")
    
    # Ensure subtask estimates are reasonable
    total_hours = sum(st.estimated_hours for st in result.subtasks)
    if total_hours > 200:
        raise ModelRetry("Total estimated hours exceeds 200. Break into smaller tasks.")
    
    return result


# =============================================================================
# 4. Analysis Agent
# =============================================================================

analysis_agent = Agent(
    model,
    result_type=AnalysisResult,
    system_prompt="""You are a data analysis assistant that provides structured insights.

When analyzing data:
1. Provide a clear, concise summary
2. Identify key findings (most important first)
3. Assess sentiment accurately
4. Provide confidence level based on data quality
5. Give actionable recommendations

Be objective and data-driven in your analysis.""",
)


@analysis_agent.tool
def fetch_historical_data(
    ctx: RunContext[None],
    metric: str,
    days: int = 30
) -> Dict[str, Any]:
    """Fetch historical data for comparison."""
    # Mock implementation
    return {
        "metric": metric,
        "period": f"last_{days}_days",
        "trend": "increasing",
        "average": 42.5,
        "min": 35.0,
        "max": 55.0
    }


@analysis_agent.tool  
def run_statistical_test(
    ctx: RunContext[None],
    test_type: str,
    data_a: List[float],
    data_b: List[float]
) -> Dict[str, Any]:
    """Run a statistical test on two datasets."""
    # Mock implementation
    return {
        "test": test_type,
        "p_value": 0.03,
        "significant": True,
        "effect_size": "medium"
    }


# =============================================================================
# 5. Code Review Agent
# =============================================================================

code_review_agent = Agent(
    model,
    result_type=CodeReview,
    system_prompt="""You are an expert code reviewer focused on quality and security.

When reviewing code:
1. Check for bugs and logic errors
2. Identify security vulnerabilities
3. Assess performance implications
4. Evaluate code style and readability
5. Consider maintainability

Be thorough but constructive. Provide specific line numbers when possible.""",
)


@code_review_agent.tool
def check_style_guide(
    ctx: RunContext[None],
    language: str
) -> Dict[str, Any]:
    """Get style guide rules for a language."""
    guides = {
        "python": {
            "max_line_length": 88,
            "indent": 4,
            "quotes": "double",
            "naming": "snake_case"
        },
        "javascript": {
            "max_line_length": 100,
            "indent": 2,
            "quotes": "single",
            "naming": "camelCase"
        }
    }
    return guides.get(language, {"note": "No specific guide available"})


@code_review_agent.tool
def scan_for_vulnerabilities(
    ctx: RunContext[None],
    code: str,
    language: str
) -> List[Dict[str, str]]:
    """Scan code for known vulnerability patterns."""
    # Mock implementation
    vulnerabilities = []
    
    # Check for common issues
    if "eval(" in code:
        vulnerabilities.append({
            "type": "code_injection",
            "severity": "critical",
            "pattern": "eval()"
        })
    
    if "password" in code.lower() and "=" in code:
        vulnerabilities.append({
            "type": "hardcoded_secret",
            "severity": "major",
            "pattern": "hardcoded password"
        })
    
    return vulnerabilities


@code_review_agent.result_validator
def validate_review(ctx: RunContext[None], result: CodeReview) -> CodeReview:
    """Ensure review is comprehensive."""
    if result.score < 50 and result.approved:
        raise ModelRetry("Cannot approve code with score below 50")
    
    if result.security_concerns and result.approved:
        raise ModelRetry("Cannot approve code with security concerns")
    
    return result


# =============================================================================
# 6. Multi-Step Agent with Retries
# =============================================================================

class ResearchOutput(BaseModel):
    """Structured research output."""
    topic: str
    summary: str = Field(..., min_length=100)
    sources: List[Dict[str, str]] = Field(..., min_items=1)
    key_points: List[str] = Field(..., min_items=3, max_items=10)
    limitations: List[str] = Field(default_factory=list)
    confidence_score: float = Field(..., ge=0, le=1)


research_agent = Agent(
    model,
    result_type=ResearchOutput,
    system_prompt="""You are a research assistant that provides well-sourced information.

Guidelines:
1. Always cite your sources
2. Distinguish between facts and opinions
3. Note any limitations or gaps in available information
4. Provide balanced perspectives
5. Rate your confidence based on source quality""",
    retries=3,  # Automatic retries on validation failure
)


@research_agent.tool
def search_web(ctx: RunContext[None], query: str, limit: int = 5) -> List[Dict[str, str]]:
    """Search the web for information."""
    # Mock implementation
    return [
        {"title": f"Result {i}", "url": f"https://example.com/{i}", "snippet": f"Information about {query}"}
        for i in range(limit)
    ]


@research_agent.tool
def search_academic(ctx: RunContext[None], query: str) -> List[Dict[str, str]]:
    """Search academic papers."""
    # Mock implementation
    return [
        {"title": "Academic Paper", "doi": "10.1234/example", "abstract": f"Research on {query}"}
    ]


# =============================================================================
# 7. Streaming and Async Support
# =============================================================================

async def stream_task_creation(user_input: str, deps: AgentDependencies):
    """Stream task creation with progress updates."""
    async with task_agent.run_stream(user_input, deps=deps) as result:
        async for message in result.stream():
            # Process streaming messages
            print(f"Progress: {message}")
        
        # Get final result
        task = await result.get_data()
        return task


# =============================================================================
# 8. Demo Functions
# =============================================================================

def demo_task_agent():
    """Demonstrate the task planning agent."""
    print("\n" + "=" * 60)
    print("TASK PLANNING AGENT")
    print("=" * 60)
    
    deps = AgentDependencies(
        user_id="user_123",
        user_name="John Developer",
        organization="TechCorp",
        permissions=["create_tasks", "assign_tasks"],
        preferences={"timezone": "UTC", "language": "en"}
    )
    
    print("\n📌 Input: 'Create a task for implementing user authentication'")
    print("\n📌 Expected Output (Task schema):")
    print(Task.schema_json(indent=2)[:500] + "...")


def demo_analysis_agent():
    """Demonstrate the analysis agent."""
    print("\n" + "=" * 60)
    print("ANALYSIS AGENT")
    print("=" * 60)
    
    print("\n📌 Input: 'Analyze Q3 sales performance'")
    print("\n📌 Expected Output (AnalysisResult schema):")
    print(AnalysisResult.schema_json(indent=2))


def demo_code_review():
    """Demonstrate the code review agent."""
    print("\n" + "=" * 60)
    print("CODE REVIEW AGENT")
    print("=" * 60)
    
    sample_code = '''
def login(username, password):
    if username == "admin" and password == "password123":
        return True
    query = f"SELECT * FROM users WHERE name='{username}'"
    result = db.execute(query)
    return bool(result)
'''
    
    print(f"\n📌 Code to Review:\n{sample_code}")
    print("\n📌 Expected Output (CodeReview schema):")
    print(CodeReview.schema_json(indent=2)[:600] + "...")


def main():
    print("=" * 60)
    print("PYDANTICAI - TYPE-SAFE AGENTS")
    print("=" * 60)
    
    demo_task_agent()
    demo_analysis_agent()
    demo_code_review()
    
    print("\n" + "=" * 60)
    print("KEY CONCEPTS SUMMARY")
    print("=" * 60)
    print("""
    1. STRUCTURED OUTPUTS
       - Pydantic models define exact output schema
       - Automatic validation on every response
       - Type hints for IDE support
       - Self-documenting contracts

    2. DEPENDENCY INJECTION
       - AgentDependencies for runtime context
       - User info, permissions, preferences
       - Database connections, API clients
       - Clean separation of concerns

    3. TOOLS WITH TYPE SAFETY
       - Typed parameters and return values
       - Automatic schema generation
       - Runtime validation

    4. RESULT VALIDATORS
       - Custom validation logic
       - ModelRetry for regeneration
       - Business rule enforcement

    5. ERROR HANDLING
       - Automatic retries on validation failure
       - Structured error messages
       - Graceful degradation

    6. STREAMING SUPPORT
       - Async streaming responses
       - Progress updates
       - Memory efficient
    """)
    
    print("\n📌 Usage Example:")
    print("""
    # Create agent with typed output
    agent = Agent(
        model,
        result_type=Task,  # Pydantic model
        system_prompt="...",
        deps_type=AgentDependencies,
    )
    
    # Run with dependencies
    deps = AgentDependencies(user_id="123", ...)
    result = agent.run_sync("Create a task for...", deps=deps)
    
    # Result is fully typed!
    print(result.data.title)  # IDE autocomplete works
    print(result.data.subtasks[0].estimated_hours)
    """)


if __name__ == "__main__":
    main()
