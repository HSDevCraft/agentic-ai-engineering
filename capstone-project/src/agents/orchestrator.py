"""
Capstone Project: Orchestrator Agent
====================================

The orchestrator is the central coordinator that:
1. Classifies user intent
2. Routes to appropriate specialist agents
3. Coordinates multi-agent workflows
4. Aggregates responses
"""

import os
from typing import TypedDict, Annotated, Literal, Optional
from dataclasses import dataclass
from enum import Enum

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    from langgraph.graph import StateGraph, END
    from langgraph.graph.message import add_messages
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
    HAS_LANGGRAPH = True
except ImportError:
    HAS_LANGGRAPH = False
    StateGraph = object
    END = "__end__"
    def add_messages(a, b): return a + b
    BaseMessage = HumanMessage = AIMessage = SystemMessage = dict
    ChatOpenAI = None


# =============================================================================
# 1. Intent Classification
# =============================================================================

class IntentType(Enum):
    RESEARCH = "research"
    DOCUMENT = "document"
    WORKFLOW = "workflow"
    REPORT = "report"
    DATA = "data"
    GENERAL = "general"
    CLARIFICATION = "clarification"


@dataclass
class ClassifiedIntent:
    """Result of intent classification."""
    intent: IntentType
    confidence: float
    entities: dict
    requires_clarification: bool
    clarification_question: Optional[str] = None


# =============================================================================
# 2. Orchestrator State
# =============================================================================

class OrchestratorState(TypedDict):
    """State flowing through the orchestrator graph."""
    messages: Annotated[list[BaseMessage], add_messages]
    intent: Optional[str]
    confidence: float
    entities: dict
    current_agent: Optional[str]
    agent_responses: dict
    final_response: Optional[str]
    iteration: int
    error: Optional[str]


# =============================================================================
# 3. Orchestrator Agent
# =============================================================================

class OrchestratorAgent:
    """
    Central orchestrator that coordinates all specialist agents.
    
    Flow:
    1. Classify intent from user message
    2. Route to appropriate agent(s)
    3. Collect and aggregate responses
    4. Return unified response
    """
    
    def __init__(
        self,
        model: str = "gpt-4-turbo-preview",
        agents: dict = None
    ):
        self.llm = ChatOpenAI(model=model, temperature=0.3)
        self.agents = agents or {}
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Build the orchestrator LangGraph."""
        
        graph = StateGraph(OrchestratorState)
        
        # Add nodes
        graph.add_node("classify", self._classify_intent)
        graph.add_node("route", self._route_to_agent)
        graph.add_node("research", self._call_research_agent)
        graph.add_node("document", self._call_document_agent)
        graph.add_node("workflow", self._call_workflow_agent)
        graph.add_node("report", self._call_report_agent)
        graph.add_node("data", self._call_data_agent)
        graph.add_node("general", self._handle_general)
        graph.add_node("aggregate", self._aggregate_responses)
        graph.add_node("clarify", self._request_clarification)
        
        # Set entry point
        graph.set_entry_point("classify")
        
        # Add edges
        graph.add_edge("classify", "route")
        
        # Conditional routing based on intent
        graph.add_conditional_edges(
            "route",
            self._get_next_agent,
            {
                "research": "research",
                "document": "document",
                "workflow": "workflow",
                "report": "report",
                "data": "data",
                "general": "general",
                "clarify": "clarify",
                "aggregate": "aggregate"
            }
        )
        
        # All agents go to aggregate
        for agent in ["research", "document", "workflow", "report", "data", "general"]:
            graph.add_edge(agent, "aggregate")
        
        # Aggregate and clarify go to END
        graph.add_edge("aggregate", END)
        graph.add_edge("clarify", END)
        
        return graph.compile()
    
    # =========================================================================
    # Node Implementations
    # =========================================================================
    
    def _classify_intent(self, state: OrchestratorState) -> dict:
        """Classify the user's intent."""
        messages = state["messages"]
        last_message = messages[-1].content if messages else ""
        
        classification_prompt = f"""Classify the user's intent into one of these categories:
- research: User wants to research a topic, find information, or learn about something
- document: User wants to process, analyze, or work with documents
- workflow: User wants to automate tasks, schedule meetings, or manage workflows
- report: User wants to generate reports, summaries, or visualizations
- data: User wants to analyze data, run queries, or get insights
- general: General conversation or questions
- clarification: The request is unclear and needs clarification

User message: {last_message}

Respond in this exact format:
INTENT: [category]
CONFIDENCE: [0.0-1.0]
ENTITIES: [key entities as JSON]
NEEDS_CLARIFICATION: [true/false]
CLARIFICATION_QUESTION: [question if needed, or "none"]"""

        response = self.llm.invoke([HumanMessage(content=classification_prompt)])
        
        # Parse response
        lines = response.content.strip().split('\n')
        intent = "general"
        confidence = 0.5
        entities = {}
        needs_clarification = False
        clarification_q = None
        
        for line in lines:
            if line.startswith("INTENT:"):
                intent = line.split(":", 1)[1].strip().lower()
            elif line.startswith("CONFIDENCE:"):
                try:
                    confidence = float(line.split(":", 1)[1].strip())
                except:
                    pass
            elif line.startswith("NEEDS_CLARIFICATION:"):
                needs_clarification = "true" in line.lower()
            elif line.startswith("CLARIFICATION_QUESTION:"):
                q = line.split(":", 1)[1].strip()
                if q.lower() != "none":
                    clarification_q = q
        
        return {
            "intent": intent,
            "confidence": confidence,
            "entities": entities,
            "iteration": state.get("iteration", 0) + 1
        }
    
    def _route_to_agent(self, state: OrchestratorState) -> dict:
        """Route to the appropriate agent based on intent."""
        return {"current_agent": state["intent"]}
    
    def _get_next_agent(self, state: OrchestratorState) -> str:
        """Determine next node based on intent."""
        intent = state.get("intent", "general")
        confidence = state.get("confidence", 0)
        
        # If low confidence, ask for clarification
        if confidence < 0.6:
            return "clarify"
        
        # Map intent to agent
        if intent in ["research", "document", "workflow", "report", "data"]:
            return intent
        
        return "general"
    
    def _call_research_agent(self, state: OrchestratorState) -> dict:
        """Call the research agent."""
        if "research" in self.agents:
            result = self.agents["research"].run(state["messages"][-1].content)
        else:
            result = self._mock_agent_response("research", state)
        
        return {
            "agent_responses": {
                **state.get("agent_responses", {}),
                "research": result
            }
        }
    
    def _call_document_agent(self, state: OrchestratorState) -> dict:
        """Call the document agent."""
        if "document" in self.agents:
            result = self.agents["document"].run(state["messages"][-1].content)
        else:
            result = self._mock_agent_response("document", state)
        
        return {
            "agent_responses": {
                **state.get("agent_responses", {}),
                "document": result
            }
        }
    
    def _call_workflow_agent(self, state: OrchestratorState) -> dict:
        """Call the workflow agent."""
        if "workflow" in self.agents:
            result = self.agents["workflow"].run(state["messages"][-1].content)
        else:
            result = self._mock_agent_response("workflow", state)
        
        return {
            "agent_responses": {
                **state.get("agent_responses", {}),
                "workflow": result
            }
        }
    
    def _call_report_agent(self, state: OrchestratorState) -> dict:
        """Call the report agent."""
        if "report" in self.agents:
            result = self.agents["report"].run(state["messages"][-1].content)
        else:
            result = self._mock_agent_response("report", state)
        
        return {
            "agent_responses": {
                **state.get("agent_responses", {}),
                "report": result
            }
        }
    
    def _call_data_agent(self, state: OrchestratorState) -> dict:
        """Call the data agent."""
        if "data" in self.agents:
            result = self.agents["data"].run(state["messages"][-1].content)
        else:
            result = self._mock_agent_response("data", state)
        
        return {
            "agent_responses": {
                **state.get("agent_responses", {}),
                "data": result
            }
        }
    
    def _handle_general(self, state: OrchestratorState) -> dict:
        """Handle general queries directly."""
        messages = state["messages"]
        
        response = self.llm.invoke([
            SystemMessage(content="You are a helpful enterprise assistant."),
            *messages
        ])
        
        return {
            "agent_responses": {
                **state.get("agent_responses", {}),
                "general": response.content
            }
        }
    
    def _aggregate_responses(self, state: OrchestratorState) -> dict:
        """Aggregate responses from all agents."""
        responses = state.get("agent_responses", {})
        
        if len(responses) == 1:
            # Single agent response
            final = list(responses.values())[0]
        else:
            # Multiple responses - synthesize
            synthesis_prompt = f"""Synthesize these agent responses into a coherent final response:

{chr(10).join(f'{agent}: {resp}' for agent, resp in responses.items())}

Provide a unified, well-structured response."""
            
            result = self.llm.invoke([HumanMessage(content=synthesis_prompt)])
            final = result.content
        
        return {
            "final_response": final,
            "messages": [AIMessage(content=final)]
        }
    
    def _request_clarification(self, state: OrchestratorState) -> dict:
        """Request clarification from user."""
        clarification = "I'd like to help you better. Could you please provide more details about what you're looking for?"
        
        return {
            "final_response": clarification,
            "messages": [AIMessage(content=clarification)]
        }
    
    def _mock_agent_response(self, agent_type: str, state: OrchestratorState) -> str:
        """Generate mock response when agent not implemented."""
        query = state["messages"][-1].content if state["messages"] else ""
        return f"[{agent_type.upper()} AGENT] Processing: {query[:100]}... (Mock response - implement actual agent)"
    
    # =========================================================================
    # Public Interface
    # =========================================================================
    
    def run(self, user_input: str) -> str:
        """Run the orchestrator on user input."""
        initial_state = {
            "messages": [HumanMessage(content=user_input)],
            "intent": None,
            "confidence": 0.0,
            "entities": {},
            "current_agent": None,
            "agent_responses": {},
            "final_response": None,
            "iteration": 0,
            "error": None
        }
        
        result = self.graph.invoke(initial_state)
        return result.get("final_response", "I couldn't process your request.")
    
    def register_agent(self, name: str, agent):
        """Register a specialist agent."""
        self.agents[name] = agent


# =============================================================================
# 4. Demo
# =============================================================================

def main():
    print("=" * 60)
    print("ORCHESTRATOR AGENT")
    print("=" * 60)
    
    print("""
📌 Orchestrator Flow:

1. CLASSIFY - Determine user intent
2. ROUTE - Select appropriate agent(s)
3. EXECUTE - Run specialist agent(s)
4. AGGREGATE - Combine responses
5. RESPOND - Return unified response

Intent Categories:
• research  - Information gathering
• document  - Document processing
• workflow  - Task automation
• report    - Report generation
• data      - Data analysis
• general   - General conversation
    """)
    
    # Example usage
    print("\n" + "-" * 60)
    print("Example Usage:")
    print("-" * 60)
    print("""
    orchestrator = OrchestratorAgent()
    
    # Register specialist agents
    orchestrator.register_agent("research", ResearchAgent())
    orchestrator.register_agent("document", DocumentAgent())
    
    # Run queries
    response = orchestrator.run("Research the latest AI trends")
    print(response)
    """)


if __name__ == "__main__":
    main()
