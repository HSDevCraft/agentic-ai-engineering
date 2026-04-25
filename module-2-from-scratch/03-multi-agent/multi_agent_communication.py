"""
Module 2.3: Multi-Agent Communication Systems
=============================================

Build multi-agent systems from scratch with:
- Message passing protocols
- Shared memory patterns
- Supervisor coordination
- Peer-to-peer communication
"""

import os
import json
import uuid
import asyncio
from typing import Dict, List, Any, Optional, Callable, Union
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from abc import ABC, abstractmethod
from collections import defaultdict
from queue import Queue, Empty
import threading
try:
    from openai import OpenAI
    from dotenv import load_dotenv
    load_dotenv()
    _client = OpenAI(api_key=os.getenv("OPENAI_API_KEY")) if os.getenv("OPENAI_API_KEY") else None
except ImportError:
    _client = None

client = _client  # backward compat


# =============================================================================
# 1. Message Protocol
# =============================================================================

class MessageType(Enum):
    """Types of messages agents can exchange."""
    REQUEST = "request"           # Ask another agent to do something
    RESPONSE = "response"         # Reply to a request
    BROADCAST = "broadcast"       # Message to all agents
    NOTIFICATION = "notification" # Informational, no response needed
    HANDOFF = "handoff"           # Transfer task to another agent
    ERROR = "error"               # Error notification


class MessagePriority(Enum):
    """Message priority levels."""
    LOW = 1
    NORMAL = 2
    HIGH = 3
    URGENT = 4


@dataclass
class Message:
    """
    Standard message format for inter-agent communication.
    
    Attributes:
        id: Unique message identifier
        type: Message type (request, response, etc.)
        sender: ID of sending agent
        recipient: ID of receiving agent (or "all" for broadcast)
        content: Message payload
        correlation_id: ID linking related messages (for request/response)
        priority: Message priority
        timestamp: When message was created
        metadata: Additional contextual information
    """
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    type: MessageType = MessageType.REQUEST
    sender: str = ""
    recipient: str = ""
    content: Any = None
    correlation_id: Optional[str] = None
    priority: MessagePriority = MessagePriority.NORMAL
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "type": self.type.value,
            "sender": self.sender,
            "recipient": self.recipient,
            "content": self.content,
            "correlation_id": self.correlation_id,
            "priority": self.priority.value,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> 'Message':
        return cls(
            id=data.get("id", str(uuid.uuid4())),
            type=MessageType(data.get("type", "request")),
            sender=data.get("sender", ""),
            recipient=data.get("recipient", ""),
            content=data.get("content"),
            correlation_id=data.get("correlation_id"),
            priority=MessagePriority(data.get("priority", 2)),
            timestamp=datetime.fromisoformat(data["timestamp"]) if "timestamp" in data else datetime.now(),
            metadata=data.get("metadata", {})
        )
    
    def create_response(self, content: Any) -> 'Message':
        """Create a response message to this message."""
        return Message(
            type=MessageType.RESPONSE,
            sender=self.recipient,
            recipient=self.sender,
            content=content,
            correlation_id=self.id
        )


# =============================================================================
# 2. Message Bus (Pub/Sub)
# =============================================================================

class MessageBus:
    """
    Central message bus for agent communication.
    
    Supports:
    - Direct messaging
    - Topic-based pub/sub
    - Message queuing
    - Priority handling
    """
    
    def __init__(self):
        self.subscribers: Dict[str, List[Callable]] = defaultdict(list)
        self.agent_queues: Dict[str, Queue] = {}
        self.message_history: List[Message] = []
        self._lock = threading.Lock()
    
    def register_agent(self, agent_id: str) -> Queue:
        """Register an agent and create its message queue."""
        with self._lock:
            if agent_id not in self.agent_queues:
                self.agent_queues[agent_id] = Queue()
            return self.agent_queues[agent_id]
    
    def unregister_agent(self, agent_id: str):
        """Unregister an agent."""
        with self._lock:
            if agent_id in self.agent_queues:
                del self.agent_queues[agent_id]
    
    def subscribe(self, topic: str, callback: Callable[[Message], None]):
        """Subscribe to a topic."""
        self.subscribers[topic].append(callback)
    
    def unsubscribe(self, topic: str, callback: Callable):
        """Unsubscribe from a topic."""
        if callback in self.subscribers[topic]:
            self.subscribers[topic].remove(callback)
    
    def publish(self, topic: str, message: Message):
        """Publish a message to a topic."""
        for callback in self.subscribers.get(topic, []):
            try:
                callback(message)
            except Exception as e:
                print(f"Error in subscriber callback: {e}")
    
    def send(self, message: Message):
        """Send a message to a specific agent or broadcast."""
        self.message_history.append(message)
        
        if message.recipient == "all":
            # Broadcast to all agents
            for agent_id, queue in self.agent_queues.items():
                if agent_id != message.sender:
                    queue.put(message)
        elif message.recipient in self.agent_queues:
            # Direct message
            self.agent_queues[message.recipient].put(message)
        
        # Also publish to topic subscribers
        topic = message.metadata.get("topic", "default")
        self.publish(topic, message)
    
    def receive(self, agent_id: str, timeout: float = None) -> Optional[Message]:
        """Receive a message for an agent."""
        if agent_id not in self.agent_queues:
            return None
        
        try:
            return self.agent_queues[agent_id].get(timeout=timeout)
        except Empty:
            return None
    
    def get_pending_count(self, agent_id: str) -> int:
        """Get number of pending messages for an agent."""
        if agent_id in self.agent_queues:
            return self.agent_queues[agent_id].qsize()
        return 0


# =============================================================================
# 3. Base Agent
# =============================================================================

class BaseAgent(ABC):
    """
    Abstract base class for all agents.
    
    Provides:
    - Message sending/receiving
    - State management
    - Lifecycle hooks
    """
    
    def __init__(
        self,
        agent_id: str,
        name: str,
        role: str,
        message_bus: MessageBus,
        model: str = "gpt-4-turbo-preview"
    ):
        self.agent_id = agent_id
        self.name = name
        self.role = role
        self.message_bus = message_bus
        self.model = model
        self.state: Dict[str, Any] = {}
        self.inbox = message_bus.register_agent(agent_id)
        self._running = False
    
    @abstractmethod
    def process_message(self, message: Message) -> Optional[Message]:
        """Process an incoming message and optionally return a response."""
        pass
    
    def send_message(
        self,
        recipient: str,
        content: Any,
        msg_type: MessageType = MessageType.REQUEST,
        **metadata
    ) -> Message:
        """Send a message to another agent."""
        message = Message(
            type=msg_type,
            sender=self.agent_id,
            recipient=recipient,
            content=content,
            metadata=metadata
        )
        self.message_bus.send(message)
        return message
    
    def broadcast(self, content: Any, **metadata) -> Message:
        """Broadcast a message to all agents."""
        return self.send_message("all", content, MessageType.BROADCAST, **metadata)
    
    def request(self, recipient: str, content: Any, timeout: float = 30.0) -> Optional[Any]:
        """Send a request and wait for response (synchronous)."""
        message = self.send_message(recipient, content, MessageType.REQUEST)
        
        # Wait for response with matching correlation_id
        start = datetime.now()
        while (datetime.now() - start).total_seconds() < timeout:
            response = self.message_bus.receive(self.agent_id, timeout=1.0)
            if response and response.correlation_id == message.id:
                return response.content
        
        return None
    
    def run(self):
        """Main agent loop."""
        self._running = True
        self.on_start()
        
        while self._running:
            message = self.message_bus.receive(self.agent_id, timeout=1.0)
            if message:
                response = self.process_message(message)
                if response:
                    self.message_bus.send(response)
        
        self.on_stop()
    
    def stop(self):
        """Stop the agent."""
        self._running = False
    
    def on_start(self):
        """Called when agent starts."""
        pass
    
    def on_stop(self):
        """Called when agent stops."""
        pass
    
    def think(self, context: str) -> str:
        """Use LLM for reasoning."""
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": f"You are {self.name}, a {self.role}."},
                {"role": "user", "content": context}
            ]
        )
        return response.choices[0].message.content


# =============================================================================
# 4. Specialized Agents
# =============================================================================

class WorkerAgent(BaseAgent):
    """
    A worker agent that performs specific tasks.
    """
    
    def __init__(
        self,
        agent_id: str,
        name: str,
        role: str,
        message_bus: MessageBus,
        skills: List[str] = None
    ):
        super().__init__(agent_id, name, role, message_bus)
        self.skills = skills or []
    
    def process_message(self, message: Message) -> Optional[Message]:
        if message.type == MessageType.REQUEST:
            # Process task request
            task = message.content
            result = self._execute_task(task)
            return message.create_response(result)
        
        elif message.type == MessageType.HANDOFF:
            # Accept handoff from another agent
            self.state["current_task"] = message.content
            return message.create_response({"status": "accepted"})
        
        return None
    
    def _execute_task(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a task using LLM."""
        prompt = f"""Execute this task:
Task: {task.get('description', 'No description')}
Context: {task.get('context', 'No context')}

Your skills: {', '.join(self.skills)}

Provide your result:"""
        
        result = self.think(prompt)
        return {
            "task_id": task.get("id"),
            "result": result,
            "agent": self.agent_id
        }


class SupervisorAgent(BaseAgent):
    """
    A supervisor agent that coordinates worker agents.
    """
    
    def __init__(
        self,
        agent_id: str,
        name: str,
        message_bus: MessageBus,
        workers: List[str] = None
    ):
        super().__init__(agent_id, name, "Supervisor", message_bus)
        self.workers = workers or []
        self.task_queue: List[Dict] = []
        self.results: Dict[str, Any] = {}
    
    def process_message(self, message: Message) -> Optional[Message]:
        if message.type == MessageType.REQUEST:
            # New task received
            self._handle_task_request(message)
            return None
        
        elif message.type == MessageType.RESPONSE:
            # Worker completed task
            self._handle_worker_response(message)
            return None
        
        return None
    
    def _handle_task_request(self, message: Message):
        """Handle incoming task request."""
        task = message.content
        
        # Determine best worker
        worker = self._select_worker(task)
        
        if worker:
            # Delegate to worker
            self.send_message(
                worker,
                task,
                MessageType.REQUEST,
                original_sender=message.sender,
                original_id=message.id
            )
        else:
            # No worker available
            self.message_bus.send(message.create_response({
                "error": "No worker available for this task"
            }))
    
    def _handle_worker_response(self, message: Message):
        """Handle worker completion."""
        result = message.content
        original_sender = message.metadata.get("original_sender")
        original_id = message.metadata.get("original_id")
        
        if original_sender:
            # Forward result to original requester
            response = Message(
                type=MessageType.RESPONSE,
                sender=self.agent_id,
                recipient=original_sender,
                content=result,
                correlation_id=original_id
            )
            self.message_bus.send(response)
        
        self.results[message.correlation_id] = result
    
    def _select_worker(self, task: Dict) -> Optional[str]:
        """Select the best worker for a task."""
        # Simple round-robin for now
        if not self.workers:
            return None
        
        # Rotate workers
        worker = self.workers[0]
        self.workers = self.workers[1:] + [self.workers[0]]
        return worker
    
    def delegate_task(self, task: Dict, worker_id: str = None):
        """Manually delegate a task to a worker."""
        worker = worker_id or self._select_worker(task)
        if worker:
            self.send_message(worker, task, MessageType.REQUEST)


# =============================================================================
# 5. Shared Memory
# =============================================================================

class SharedMemory:
    """
    Shared memory space for agent collaboration.
    
    Supports:
    - Key-value storage
    - Versioning
    - Conflict resolution
    - Change notifications
    """
    
    def __init__(self):
        self._data: Dict[str, Any] = {}
        self._versions: Dict[str, int] = {}
        self._history: Dict[str, List[tuple]] = defaultdict(list)
        self._watchers: Dict[str, List[Callable]] = defaultdict(list)
        self._lock = threading.Lock()
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get a value from shared memory."""
        return self._data.get(key, default)
    
    def set(self, key: str, value: Any, agent_id: str = "unknown") -> int:
        """Set a value in shared memory."""
        with self._lock:
            version = self._versions.get(key, 0) + 1
            self._versions[key] = version
            
            old_value = self._data.get(key)
            self._data[key] = value
            
            # Record history
            self._history[key].append((version, value, agent_id, datetime.now()))
            
            # Notify watchers
            for callback in self._watchers.get(key, []):
                try:
                    callback(key, old_value, value, agent_id)
                except Exception as e:
                    print(f"Watcher error: {e}")
            
            return version
    
    def update(self, key: str, update_fn: Callable[[Any], Any], agent_id: str = "unknown") -> Any:
        """Atomically update a value."""
        with self._lock:
            current = self._data.get(key)
            new_value = update_fn(current)
            self.set(key, new_value, agent_id)
            return new_value
    
    def watch(self, key: str, callback: Callable[[str, Any, Any, str], None]):
        """Watch for changes to a key."""
        self._watchers[key].append(callback)
    
    def unwatch(self, key: str, callback: Callable):
        """Stop watching a key."""
        if callback in self._watchers[key]:
            self._watchers[key].remove(callback)
    
    def get_history(self, key: str, limit: int = 10) -> List[tuple]:
        """Get change history for a key."""
        return self._history[key][-limit:]
    
    def get_version(self, key: str) -> int:
        """Get current version of a key."""
        return self._versions.get(key, 0)
    
    def compare_and_set(self, key: str, expected_version: int, value: Any, agent_id: str) -> bool:
        """Set value only if version matches (optimistic locking)."""
        with self._lock:
            if self._versions.get(key, 0) == expected_version:
                self.set(key, value, agent_id)
                return True
            return False


# =============================================================================
# 6. Multi-Agent Orchestrator
# =============================================================================

class MultiAgentOrchestrator:
    """
    Orchestrates multiple agents working together.
    
    Supports:
    - Agent registration
    - Task distribution
    - Result aggregation
    - Workflow management
    """
    
    def __init__(self):
        self.message_bus = MessageBus()
        self.shared_memory = SharedMemory()
        self.agents: Dict[str, BaseAgent] = {}
        self.workflows: Dict[str, List[dict]] = {}
    
    def register_agent(self, agent: BaseAgent):
        """Register an agent with the orchestrator."""
        self.agents[agent.agent_id] = agent
    
    def create_worker(
        self,
        name: str,
        role: str,
        skills: List[str] = None
    ) -> WorkerAgent:
        """Create and register a worker agent."""
        agent_id = f"worker_{name.lower().replace(' ', '_')}"
        agent = WorkerAgent(agent_id, name, role, self.message_bus, skills)
        self.register_agent(agent)
        return agent
    
    def create_supervisor(
        self,
        name: str,
        workers: List[str] = None
    ) -> SupervisorAgent:
        """Create and register a supervisor agent."""
        agent_id = f"supervisor_{name.lower().replace(' ', '_')}"
        agent = SupervisorAgent(agent_id, name, self.message_bus, workers)
        self.register_agent(agent)
        return agent
    
    def define_workflow(self, name: str, steps: List[dict]):
        """Define a workflow for multi-agent collaboration."""
        self.workflows[name] = steps
    
    def execute_workflow(self, workflow_name: str, initial_input: Any) -> Dict[str, Any]:
        """Execute a defined workflow."""
        if workflow_name not in self.workflows:
            raise ValueError(f"Unknown workflow: {workflow_name}")
        
        steps = self.workflows[workflow_name]
        current_input = initial_input
        results = []
        
        for step in steps:
            agent_id = step.get("agent")
            action = step.get("action", "process")
            
            if agent_id not in self.agents:
                raise ValueError(f"Unknown agent: {agent_id}")
            
            agent = self.agents[agent_id]
            
            # Create task message
            task = {
                "action": action,
                "input": current_input,
                "context": step.get("context", {})
            }
            
            # Send and wait for response
            response = agent.request(agent_id, task)
            
            if response:
                results.append({
                    "step": step.get("name", agent_id),
                    "result": response
                })
                current_input = response.get("result", response)
            else:
                results.append({
                    "step": step.get("name", agent_id),
                    "error": "Timeout or no response"
                })
                break
        
        return {
            "workflow": workflow_name,
            "results": results,
            "final_output": current_input
        }
    
    def run_parallel(self, tasks: List[Dict], agents: List[str] = None) -> List[Any]:
        """Run tasks in parallel across agents."""
        target_agents = agents or list(self.agents.keys())
        results = []
        threads = []
        
        def run_task(agent_id: str, task: Dict, result_list: List):
            agent = self.agents.get(agent_id)
            if agent:
                response = agent.request(agent_id, task)
                result_list.append((agent_id, response))
        
        # Distribute tasks
        for i, task in enumerate(tasks):
            agent_id = target_agents[i % len(target_agents)]
            t = threading.Thread(target=run_task, args=(agent_id, task, results))
            threads.append(t)
            t.start()
        
        # Wait for all
        for t in threads:
            t.join()
        
        return results


# =============================================================================
# 7. Demo
# =============================================================================

def main():
    print("=" * 60)
    print("MULTI-AGENT COMMUNICATION SYSTEMS")
    print("=" * 60)
    
    # Create orchestrator
    orchestrator = MultiAgentOrchestrator()
    
    # Create agents
    print("\n📌 Creating Agents:")
    researcher = orchestrator.create_worker(
        "Alice", "Researcher",
        skills=["web_search", "analysis", "summarization"]
    )
    print(f"   Created: {researcher.name} ({researcher.role})")
    
    writer = orchestrator.create_worker(
        "Bob", "Writer",
        skills=["writing", "editing", "formatting"]
    )
    print(f"   Created: {writer.name} ({writer.role})")
    
    supervisor = orchestrator.create_supervisor(
        "Carol",
        workers=[researcher.agent_id, writer.agent_id]
    )
    print(f"   Created: {supervisor.name} (Supervisor)")
    
    # Define workflow
    print("\n📌 Workflow Definition:")
    orchestrator.define_workflow("content_creation", [
        {
            "name": "Research Phase",
            "agent": researcher.agent_id,
            "action": "research",
            "context": {"depth": "comprehensive"}
        },
        {
            "name": "Writing Phase",
            "agent": writer.agent_id,
            "action": "write",
            "context": {"format": "blog_post"}
        }
    ])
    print("   Defined: content_creation workflow")
    
    # Show message format
    print("\n📌 Message Format:")
    sample_msg = Message(
        type=MessageType.REQUEST,
        sender="supervisor_carol",
        recipient="worker_alice",
        content={"task": "Research AI agents"},
        priority=MessagePriority.HIGH
    )
    print(f"   {json.dumps(sample_msg.to_dict(), indent=4)}")
    
    # Show shared memory
    print("\n📌 Shared Memory:")
    memory = orchestrator.shared_memory
    memory.set("project_status", "in_progress", "supervisor")
    memory.set("findings", [], "researcher")
    print(f"   project_status: {memory.get('project_status')}")
    print(f"   version: {memory.get_version('project_status')}")
    
    print("\n" + "=" * 60)
    print("COMMUNICATION PATTERNS SUMMARY")
    print("=" * 60)
    print("""
    1. MESSAGE PASSING
       - Structured Message format
       - Request/Response pattern
       - Broadcast support
       - Priority handling

    2. MESSAGE BUS
       - Central communication hub
       - Per-agent queues
       - Topic-based pub/sub
       - Message history

    3. AGENT TYPES
       - WorkerAgent: Executes tasks
       - SupervisorAgent: Coordinates workers
       - BaseAgent: Foundation for custom agents

    4. SHARED MEMORY
       - Key-value storage
       - Versioning & history
       - Change watchers
       - Optimistic locking

    5. ORCHESTRATOR
       - Agent management
       - Workflow definition
       - Parallel execution
       - Result aggregation
    """)


if __name__ == "__main__":
    main()
