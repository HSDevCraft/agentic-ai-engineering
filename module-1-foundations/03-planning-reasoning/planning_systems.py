"""
Module 1.3: Planning & Reasoning Systems
=========================================

Comprehensive implementation of planning systems for AI agents.
Covers task decomposition, hierarchical planning, and execution strategies.
"""

import os
import json
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime

try:
    from openai import OpenAI
    from dotenv import load_dotenv
    load_dotenv()
    _client = OpenAI(api_key=os.getenv("OPENAI_API_KEY")) if os.getenv("OPENAI_API_KEY") else None
except ImportError:
    _client = None

client = _client  # backward compat


# =============================================================================
# 1. Core Data Structures
# =============================================================================

class TaskStatus(Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"


class TaskPriority(Enum):
    CRITICAL = 1
    HIGH = 2
    MEDIUM = 3
    LOW = 4


@dataclass
class Task:
    """Represents a single task in a plan."""
    id: str
    description: str
    status: TaskStatus = TaskStatus.PENDING
    priority: TaskPriority = TaskPriority.MEDIUM
    dependencies: List[str] = field(default_factory=list)
    subtasks: List['Task'] = field(default_factory=list)
    estimated_duration: Optional[int] = None  # minutes
    assigned_tool: Optional[str] = None
    result: Optional[Any] = None
    error: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.now)
    completed_at: Optional[datetime] = None
    
    def is_ready(self, completed_tasks: set) -> bool:
        """Check if all dependencies are satisfied."""
        return all(dep in completed_tasks for dep in self.dependencies)
    
    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "description": self.description,
            "status": self.status.value,
            "priority": self.priority.value,
            "dependencies": self.dependencies,
            "subtasks": [st.to_dict() for st in self.subtasks],
            "estimated_duration": self.estimated_duration,
            "assigned_tool": self.assigned_tool
        }


@dataclass
class Plan:
    """Represents a complete execution plan."""
    goal: str
    tasks: List[Task] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def get_ready_tasks(self) -> List[Task]:
        """Get all tasks that are ready to execute."""
        completed = {t.id for t in self.tasks if t.status == TaskStatus.COMPLETED}
        return [
            t for t in self.tasks 
            if t.status == TaskStatus.PENDING and t.is_ready(completed)
        ]
    
    def get_critical_path(self) -> List[Task]:
        """Calculate the critical path through the plan."""
        # Build dependency graph
        task_map = {t.id: t for t in self.tasks}
        
        # Calculate earliest start times
        earliest = {}
        for task in self.tasks:
            if not task.dependencies:
                earliest[task.id] = 0
            else:
                earliest[task.id] = max(
                    earliest.get(dep, 0) + task_map.get(dep, Task("", "")).estimated_duration or 0
                    for dep in task.dependencies
                )
        
        # Find path with maximum duration
        max_time = max(earliest.values()) if earliest else 0
        critical = [t for t in self.tasks if earliest.get(t.id, 0) == max_time]
        return critical


# =============================================================================
# 2. Task Decomposer
# =============================================================================

class TaskDecomposer:
    """
    Decomposes complex goals into executable task hierarchies.
    
    Uses LLM to understand goals and break them into:
    - Atomic tasks (can be executed directly)
    - Composite tasks (contain subtasks)
    - Dependencies between tasks
    """
    
    def __init__(self, model: str = "gpt-4-turbo-preview"):
        self.model = model
        self.decomposition_prompt = """You are a task planning expert. Decompose the following goal into a structured task hierarchy.

GOAL: {goal}

CONTEXT: {context}

AVAILABLE TOOLS: {tools}

Create a detailed task breakdown following these rules:
1. Each task should be atomic (single action) or clearly decomposable
2. Identify dependencies between tasks
3. Estimate duration in minutes
4. Assign appropriate tools where applicable
5. Set priority (1=critical, 2=high, 3=medium, 4=low)

Respond in this JSON format:
{{
    "tasks": [
        {{
            "id": "task_1",
            "description": "Clear description of the task",
            "dependencies": [],
            "estimated_duration": 5,
            "priority": 3,
            "tool": "tool_name or null",
            "subtasks": []
        }}
    ],
    "execution_strategy": "sequential|parallel|mixed",
    "total_estimated_duration": 30,
    "risks": ["potential risk 1", "potential risk 2"]
}}"""

    def decompose(
        self,
        goal: str,
        context: str = "",
        available_tools: List[str] = None
    ) -> Plan:
        """Decompose a goal into a structured plan."""
        tools_str = ", ".join(available_tools) if available_tools else "None specified"
        
        response = client.chat.completions.create(
            model=self.model,
            messages=[{
                "role": "user",
                "content": self.decomposition_prompt.format(
                    goal=goal,
                    context=context,
                    tools=tools_str
                )
            }],
            response_format={"type": "json_object"}
        )
        
        result = json.loads(response.choices[0].message.content)
        
        # Convert to Task objects
        tasks = []
        for task_data in result.get("tasks", []):
            task = self._create_task(task_data)
            tasks.append(task)
        
        plan = Plan(
            goal=goal,
            tasks=tasks,
            metadata={
                "execution_strategy": result.get("execution_strategy", "sequential"),
                "total_estimated_duration": result.get("total_estimated_duration"),
                "risks": result.get("risks", [])
            }
        )
        
        return plan
    
    def _create_task(self, task_data: dict) -> Task:
        """Create a Task object from dictionary data."""
        subtasks = [
            self._create_task(st) 
            for st in task_data.get("subtasks", [])
        ]
        
        return Task(
            id=task_data.get("id", f"task_{id(task_data)}"),
            description=task_data.get("description", ""),
            priority=TaskPriority(task_data.get("priority", 3)),
            dependencies=task_data.get("dependencies", []),
            subtasks=subtasks,
            estimated_duration=task_data.get("estimated_duration"),
            assigned_tool=task_data.get("tool")
        )


# =============================================================================
# 3. Hierarchical Planner
# =============================================================================

class HierarchicalPlanner:
    """
    Implements hierarchical task network (HTN) style planning.
    
    Supports:
    - Multi-level task decomposition
    - Method selection for abstract tasks
    - Precondition checking
    - Backtracking on failure
    """
    
    def __init__(self):
        self.methods: Dict[str, List[Callable]] = {}
        self.operators: Dict[str, Callable] = {}
    
    def register_method(self, task_type: str, method: Callable):
        """Register a decomposition method for a task type."""
        if task_type not in self.methods:
            self.methods[task_type] = []
        self.methods[task_type].append(method)
    
    def register_operator(self, name: str, operator: Callable):
        """Register a primitive operator (executable action)."""
        self.operators[name] = operator
    
    def plan(self, goal: Task, state: Dict[str, Any]) -> List[Task]:
        """
        Generate a plan to achieve the goal from the current state.
        
        Uses depth-first search with backtracking.
        """
        return self._decompose(goal, state, [])
    
    def _decompose(
        self,
        task: Task,
        state: Dict[str, Any],
        plan: List[Task]
    ) -> Optional[List[Task]]:
        """Recursively decompose a task."""
        # Check if it's a primitive task
        if task.assigned_tool in self.operators:
            # Execute and add to plan
            plan.append(task)
            return plan
        
        # Try each applicable method
        task_type = self._get_task_type(task)
        methods = self.methods.get(task_type, [])
        
        for method in methods:
            subtasks = method(task, state)
            if subtasks is None:
                continue
            
            # Try to decompose all subtasks
            new_plan = plan.copy()
            success = True
            
            for subtask in subtasks:
                result = self._decompose(subtask, state, new_plan)
                if result is None:
                    success = False
                    break
                new_plan = result
            
            if success:
                return new_plan
        
        return None
    
    def _get_task_type(self, task: Task) -> str:
        """Extract task type from description."""
        # Simple heuristic - first word
        return task.description.split()[0].lower() if task.description else "unknown"


# =============================================================================
# 4. Plan Executor
# =============================================================================

class PlanExecutor:
    """
    Executes plans with support for:
    - Sequential and parallel execution
    - Error handling and retry
    - Progress tracking
    - Dynamic replanning
    """
    
    def __init__(self, tools: Dict[str, Callable] = None):
        self.tools = tools or {}
        self.execution_history: List[Dict] = []
    
    def execute(
        self,
        plan: Plan,
        on_progress: Callable[[Task, str], None] = None
    ) -> Dict[str, Any]:
        """Execute a plan and return results."""
        results = {}
        completed = set()
        
        while True:
            ready_tasks = plan.get_ready_tasks()
            
            if not ready_tasks:
                # Check if all done or blocked
                pending = [t for t in plan.tasks if t.status == TaskStatus.PENDING]
                if not pending:
                    break
                else:
                    # Tasks are blocked
                    for t in pending:
                        t.status = TaskStatus.BLOCKED
                    break
            
            # Execute ready tasks
            for task in ready_tasks:
                if on_progress:
                    on_progress(task, "starting")
                
                task.status = TaskStatus.IN_PROGRESS
                
                try:
                    result = self._execute_task(task)
                    task.result = result
                    task.status = TaskStatus.COMPLETED
                    task.completed_at = datetime.now()
                    completed.add(task.id)
                    results[task.id] = result
                    
                    if on_progress:
                        on_progress(task, "completed")
                        
                except Exception as e:
                    task.status = TaskStatus.FAILED
                    task.error = str(e)
                    
                    if on_progress:
                        on_progress(task, f"failed: {e}")
                
                self.execution_history.append({
                    "task_id": task.id,
                    "status": task.status.value,
                    "timestamp": datetime.now().isoformat()
                })
        
        return {
            "results": results,
            "completed": len(completed),
            "total": len(plan.tasks),
            "success": all(t.status == TaskStatus.COMPLETED for t in plan.tasks)
        }
    
    def _execute_task(self, task: Task) -> Any:
        """Execute a single task."""
        if task.assigned_tool and task.assigned_tool in self.tools:
            return self.tools[task.assigned_tool](task.description)
        
        # Default: use LLM to execute
        response = client.chat.completions.create(
            model="gpt-4-turbo-preview",
            messages=[{
                "role": "user",
                "content": f"Execute this task and provide the result:\n\n{task.description}"
            }]
        )
        return response.choices[0].message.content


# =============================================================================
# 5. ReAct-Style Planner
# =============================================================================

class ReActPlanner:
    """
    Combines reasoning and acting in an interleaved fashion.
    
    Pattern:
    1. Thought - Reason about current state
    2. Action - Decide what to do
    3. Observation - See the result
    4. Repeat until goal achieved
    """
    
    def __init__(self, tools: Dict[str, Callable], model: str = "gpt-4-turbo-preview"):
        self.tools = tools
        self.model = model
        self.max_iterations = 10
        
        self.system_prompt = """You are a planning agent that uses reasoning and actions to achieve goals.

Available tools:
{tools}

For each step, output in this exact format:
Thought: [Your reasoning about what to do next]
Action: [tool_name]
Action Input: [input for the tool as JSON]

When you have achieved the goal, output:
Thought: [Final reasoning]
Action: finish
Action Input: {{"answer": "your final answer"}}

Always think step by step and verify your progress."""

    def run(self, goal: str, context: str = "") -> Dict[str, Any]:
        """Run the ReAct loop until goal is achieved."""
        tools_desc = "\n".join([
            f"- {name}: {func.__doc__ or 'No description'}"
            for name, func in self.tools.items()
        ])
        
        messages = [
            {"role": "system", "content": self.system_prompt.format(tools=tools_desc)},
            {"role": "user", "content": f"Goal: {goal}\n\nContext: {context}"}
        ]
        
        trajectory = []
        
        for i in range(self.max_iterations):
            # Get next action
            response = client.chat.completions.create(
                model=self.model,
                messages=messages
            )
            
            assistant_msg = response.choices[0].message.content
            messages.append({"role": "assistant", "content": assistant_msg})
            
            # Parse response
            thought, action, action_input = self._parse_response(assistant_msg)
            
            step = {
                "iteration": i + 1,
                "thought": thought,
                "action": action,
                "action_input": action_input
            }
            
            # Check for finish
            if action == "finish":
                step["observation"] = "Goal achieved"
                trajectory.append(step)
                return {
                    "success": True,
                    "answer": action_input.get("answer", ""),
                    "trajectory": trajectory,
                    "iterations": i + 1
                }
            
            # Execute action
            if action in self.tools:
                try:
                    observation = self.tools[action](action_input)
                    step["observation"] = str(observation)
                except Exception as e:
                    step["observation"] = f"Error: {e}"
            else:
                step["observation"] = f"Unknown tool: {action}"
            
            trajectory.append(step)
            
            # Add observation to messages
            messages.append({
                "role": "user",
                "content": f"Observation: {step['observation']}"
            })
        
        return {
            "success": False,
            "answer": "Max iterations reached",
            "trajectory": trajectory,
            "iterations": self.max_iterations
        }
    
    def _parse_response(self, response: str) -> tuple:
        """Parse thought, action, and action input from response."""
        thought = ""
        action = ""
        action_input = {}
        
        lines = response.strip().split('\n')
        
        for i, line in enumerate(lines):
            if line.startswith("Thought:"):
                thought = line[8:].strip()
            elif line.startswith("Action:"):
                action = line[7:].strip()
            elif line.startswith("Action Input:"):
                input_str = line[13:].strip()
                # Collect multi-line JSON
                for j in range(i + 1, len(lines)):
                    if not lines[j].startswith(("Thought:", "Action:", "Observation:")):
                        input_str += lines[j]
                try:
                    action_input = json.loads(input_str)
                except:
                    action_input = {"raw": input_str}
                break
        
        return thought, action, action_input


# =============================================================================
# 6. Plan-and-Execute Pattern
# =============================================================================

class PlanAndExecuteAgent:
    """
    Two-phase approach:
    1. Planning phase - Create complete plan upfront
    2. Execution phase - Execute plan step by step
    
    Supports replanning on failure.
    """
    
    def __init__(self, tools: Dict[str, Callable]):
        self.decomposer = TaskDecomposer()
        self.executor = PlanExecutor(tools)
        self.tools = tools
    
    def run(self, goal: str, max_replans: int = 3) -> Dict[str, Any]:
        """Run plan-and-execute loop."""
        tool_names = list(self.tools.keys())
        
        for attempt in range(max_replans):
            # Planning phase
            print(f"\n📋 Planning (attempt {attempt + 1})...")
            plan = self.decomposer.decompose(goal, available_tools=tool_names)
            
            print(f"   Created plan with {len(plan.tasks)} tasks")
            for task in plan.tasks:
                print(f"   - [{task.priority.name}] {task.description}")
            
            # Execution phase
            print("\n🚀 Executing...")
            result = self.executor.execute(
                plan,
                on_progress=lambda t, s: print(f"   {t.id}: {s}")
            )
            
            if result["success"]:
                return {
                    "success": True,
                    "result": result,
                    "plan": plan,
                    "attempts": attempt + 1
                }
            
            # Analyze failure and replan
            failed_tasks = [t for t in plan.tasks if t.status == TaskStatus.FAILED]
            print(f"\n⚠️ {len(failed_tasks)} tasks failed, replanning...")
        
        return {
            "success": False,
            "result": result,
            "plan": plan,
            "attempts": max_replans
        }


# =============================================================================
# 7. Demo
# =============================================================================

def demo_task_decomposition():
    """Demonstrate task decomposition."""
    print("=" * 60)
    print("TASK DECOMPOSITION DEMO")
    print("=" * 60)
    
    decomposer = TaskDecomposer()
    
    goal = "Create a comprehensive market analysis report for AI agents"
    tools = ["web_search", "analyze_data", "generate_chart", "write_report"]
    
    print(f"\n🎯 Goal: {goal}")
    print(f"🔧 Available tools: {', '.join(tools)}")
    
    plan = decomposer.decompose(goal, available_tools=tools)
    
    print(f"\n📋 Generated Plan ({len(plan.tasks)} tasks):")
    print("-" * 40)
    
    for task in plan.tasks:
        deps = f" [depends on: {', '.join(task.dependencies)}]" if task.dependencies else ""
        tool = f" ({task.assigned_tool})" if task.assigned_tool else ""
        print(f"  [{task.priority.name}] {task.description}{tool}{deps}")
    
    print(f"\n📊 Metadata:")
    print(f"   Strategy: {plan.metadata.get('execution_strategy')}")
    print(f"   Estimated time: {plan.metadata.get('total_estimated_duration')} minutes")
    print(f"   Risks: {', '.join(plan.metadata.get('risks', []))}")


def demo_react_planner():
    """Demonstrate ReAct-style planning."""
    print("\n" + "=" * 60)
    print("REACT PLANNER DEMO")
    print("=" * 60)
    
    # Mock tools
    def search(query: dict) -> str:
        """Search the web for information."""
        return f"Found 5 results for: {query.get('query', 'unknown')}"
    
    def calculate(expr: dict) -> str:
        """Perform calculations."""
        try:
            return str(eval(expr.get('expression', '0')))
        except:
            return "Calculation error"
    
    tools = {"search": search, "calculate": calculate}
    
    print("""
📌 ReAct Pattern:
   Thought → Action → Observation → Repeat

Example trajectory will be shown when run with API key.
    """)


def main():
    demo_task_decomposition()
    demo_react_planner()
    
    print("\n" + "=" * 60)
    print("PLANNING SYSTEMS SUMMARY")
    print("=" * 60)
    print("""
    1. TASK DECOMPOSITION
       - Break complex goals into subtasks
       - Identify dependencies
       - Estimate durations
       - Assign tools

    2. HIERARCHICAL PLANNING (HTN)
       - Multi-level decomposition
       - Method selection
       - Backtracking support

    3. PLAN EXECUTOR
       - Sequential/parallel execution
       - Progress tracking
       - Error handling

    4. REACT PLANNER
       - Interleaved reasoning and acting
       - Dynamic observation-based planning
       - Flexible goal achievement

    5. PLAN-AND-EXECUTE
       - Upfront planning
       - Step-by-step execution
       - Replanning on failure
    """)


if __name__ == "__main__":
    main()
