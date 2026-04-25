"""
Module 3.1: LangGraph Fundamentals
==================================

LangGraph is a library for building stateful, multi-actor applications with LLMs.
It extends LangChain with graph-based orchestration.
"""

import os
from typing import TypedDict, Annotated, Sequence, Optional
from dataclasses import dataclass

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
    print("Note: LangGraph not installed. Run: pip install langgraph langchain-openai")
    # Stubs for module to still load
    StateGraph = object
    END = "__end__"
    def add_messages(a, b): return a + b
    BaseMessage = dict
    HumanMessage = dict
    AIMessage = dict
    SystemMessage = dict


# =============================================================================
# 1. Understanding State in LangGraph
# =============================================================================

class BasicState(TypedDict):
    """
    State is the central concept in LangGraph.
    It's a TypedDict that flows through the graph nodes.
    
    Key points:
    - State is immutable between nodes
    - Each node receives state and returns updates
    - State updates are merged automatically
    """
    messages: Annotated[Sequence[BaseMessage], add_messages]
    current_step: str
    iteration_count: int


# =============================================================================
# 2. Basic Graph Structure
# =============================================================================

def create_basic_chatbot():
    """
    Create a simple chatbot graph to understand the basics.
    
    Graph Structure:
    START → chatbot → END
    """
    
    # Initialize LLM
    llm = ChatOpenAI(model="gpt-4-turbo-preview", temperature=0.7)
    
    # Define the chatbot node
    def chatbot_node(state: BasicState) -> dict:
        """Process messages and generate a response."""
        messages = state["messages"]
        response = llm.invoke(messages)
        
        return {
            "messages": [response],
            "current_step": "completed",
            "iteration_count": state["iteration_count"] + 1
        }
    
    # Build the graph
    graph = StateGraph(BasicState)
    
    # Add nodes
    graph.add_node("chatbot", chatbot_node)
    
    # Define edges
    graph.set_entry_point("chatbot")
    graph.add_edge("chatbot", END)
    
    # Compile
    return graph.compile()


# =============================================================================
# 3. Conditional Routing
# =============================================================================

class RouterState(TypedDict):
    """State for a routing example."""
    messages: Annotated[Sequence[BaseMessage], add_messages]
    query_type: str
    response: str


def create_router_graph():
    """
    Create a graph that routes based on query type.
    
    Graph Structure:
    START → classifier → [technical|general|unknown] → responder → END
    """
    
    llm = ChatOpenAI(model="gpt-4-turbo-preview", temperature=0.3)
    
    # Classifier node
    def classifier_node(state: RouterState) -> dict:
        """Classify the user's query."""
        messages = state["messages"]
        last_message = messages[-1].content if messages else ""
        
        classification_prompt = f"""Classify this query into one of: technical, general, unknown

Query: {last_message}

Respond with just the category name."""
        
        response = llm.invoke([HumanMessage(content=classification_prompt)])
        query_type = response.content.strip().lower()
        
        # Normalize to expected values
        if "technical" in query_type:
            query_type = "technical"
        elif "general" in query_type:
            query_type = "general"
        else:
            query_type = "unknown"
        
        return {"query_type": query_type}
    
    # Technical responder
    def technical_responder(state: RouterState) -> dict:
        """Handle technical queries."""
        messages = state["messages"]
        
        system = SystemMessage(content="You are a technical expert. Provide detailed, accurate technical answers.")
        response = llm.invoke([system] + list(messages))
        
        return {"response": response.content, "messages": [response]}
    
    # General responder
    def general_responder(state: RouterState) -> dict:
        """Handle general queries."""
        messages = state["messages"]
        
        system = SystemMessage(content="You are a helpful assistant. Provide friendly, clear answers.")
        response = llm.invoke([system] + list(messages))
        
        return {"response": response.content, "messages": [response]}
    
    # Unknown handler
    def unknown_handler(state: RouterState) -> dict:
        """Handle unknown queries."""
        return {
            "response": "I'm not sure how to categorize this query. Could you please rephrase?",
            "messages": [AIMessage(content="I'm not sure how to categorize this query. Could you please rephrase?")]
        }
    
    # Routing function
    def route_query(state: RouterState) -> str:
        """Determine which node to route to based on query type."""
        return state["query_type"]
    
    # Build graph
    graph = StateGraph(RouterState)
    
    # Add nodes
    graph.add_node("classifier", classifier_node)
    graph.add_node("technical", technical_responder)
    graph.add_node("general", general_responder)
    graph.add_node("unknown", unknown_handler)
    
    # Add edges
    graph.set_entry_point("classifier")
    
    # Conditional routing from classifier
    graph.add_conditional_edges(
        "classifier",
        route_query,
        {
            "technical": "technical",
            "general": "general",
            "unknown": "unknown"
        }
    )
    
    # All responders go to END
    graph.add_edge("technical", END)
    graph.add_edge("general", END)
    graph.add_edge("unknown", END)
    
    return graph.compile()


# =============================================================================
# 4. Cycles and Loops (ReAct Pattern)
# =============================================================================

class AgentState(TypedDict):
    """State for an agent with tool use."""
    messages: Annotated[Sequence[BaseMessage], add_messages]
    tool_calls: list
    iterations: int
    final_answer: str


def create_react_agent_graph():
    """
    Create a ReAct-style agent graph with cycles.
    
    Graph Structure:
    START → agent → should_continue? → [tools|end]
                ↑                          |
                └──────────────────────────┘
    """
    
    llm = ChatOpenAI(model="gpt-4-turbo-preview", temperature=0.3)
    
    # Available tools (simplified)
    tools = {
        "calculator": lambda x: str(eval(x)),
        "search": lambda x: f"Search results for: {x}"
    }
    
    # Agent node - decides what to do
    def agent_node(state: AgentState) -> dict:
        """The agent decides whether to use a tool or respond."""
        messages = state["messages"]
        
        # Simple prompt for tool decision
        system = SystemMessage(content="""You are an AI assistant with tools.
Available tools: calculator(expression), search(query)

If you need a tool, respond: TOOL: tool_name(argument)
If you can answer directly, respond: ANSWER: your response""")
        
        response = llm.invoke([system] + list(messages))
        content = response.content
        
        # Parse response
        if content.startswith("TOOL:"):
            tool_call = content.replace("TOOL:", "").strip()
            return {
                "tool_calls": [tool_call],
                "iterations": state["iterations"] + 1,
                "messages": [response]
            }
        else:
            answer = content.replace("ANSWER:", "").strip()
            return {
                "tool_calls": [],
                "final_answer": answer,
                "iterations": state["iterations"] + 1,
                "messages": [response]
            }
    
    # Tool execution node
    def tool_node(state: AgentState) -> dict:
        """Execute the requested tool."""
        tool_calls = state["tool_calls"]
        results = []
        
        for call in tool_calls:
            # Parse tool call (simplified)
            if "calculator" in call:
                expr = call.split("(")[1].rstrip(")")
                result = tools["calculator"](expr)
            elif "search" in call:
                query = call.split("(")[1].rstrip(")")
                result = tools["search"](query)
            else:
                result = "Unknown tool"
            
            results.append(f"Tool result: {result}")
        
        return {
            "messages": [AIMessage(content="\n".join(results))],
            "tool_calls": []
        }
    
    # Routing function
    def should_continue(state: AgentState) -> str:
        """Decide whether to continue or end."""
        if state["tool_calls"]:
            return "tools"
        if state["iterations"] >= 5:
            return "end"
        if state.get("final_answer"):
            return "end"
        return "end"
    
    # Build graph
    graph = StateGraph(AgentState)
    
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    
    graph.set_entry_point("agent")
    
    graph.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            "end": END
        }
    )
    
    # After tools, go back to agent
    graph.add_edge("tools", "agent")
    
    return graph.compile()


# =============================================================================
# 5. Visualization
# =============================================================================

def visualize_graph(graph, filename: str = "graph"):
    """Generate a visualization of the graph structure."""
    try:
        # Get the graph representation
        print(f"\n📊 Graph Structure for {filename}:")
        print(graph.get_graph().draw_ascii())
    except Exception as e:
        print(f"Visualization not available: {e}")


# =============================================================================
# 6. Demonstration
# =============================================================================

def main():
    print("=" * 60)
    print("LANGGRAPH FUNDAMENTALS")
    print("=" * 60)
    
    # Example 1: Basic Chatbot
    print("\n📌 Example 1: Basic Chatbot Graph")
    print("-" * 40)
    print("""
    Graph: START → chatbot → END
    
    This is the simplest possible graph:
    - Single node that processes messages
    - Direct path from start to end
    """)
    
    # Example 2: Router
    print("\n📌 Example 2: Conditional Router Graph")
    print("-" * 40)
    print("""
    Graph: START → classifier ─┬─ technical → END
                               ├─ general → END
                               └─ unknown → END
    
    Key concepts:
    - Conditional edges route based on state
    - Multiple possible paths through graph
    """)
    
    # Example 3: ReAct Agent
    print("\n📌 Example 3: ReAct Agent with Cycles")
    print("-" * 40)
    print("""
    Graph: START → agent ─┬─ tools ─┐
                   ↑      │         │
                   └──────┘         │
                          └─ END ←──┘
    
    Key concepts:
    - Cycles allow iterative processing
    - Conditional routing for tool use vs. final answer
    - Max iterations prevent infinite loops
    """)
    
    # Show code to run
    print("\n" + "=" * 60)
    print("TO RUN THESE EXAMPLES:")
    print("=" * 60)
    print("""
    # 1. Basic chatbot
    chatbot = create_basic_chatbot()
    result = chatbot.invoke({
        "messages": [HumanMessage(content="Hello!")],
        "current_step": "start",
        "iteration_count": 0
    })
    
    # 2. Router
    router = create_router_graph()
    result = router.invoke({
        "messages": [HumanMessage(content="How do I use Python decorators?")],
        "query_type": "",
        "response": ""
    })
    
    # 3. ReAct agent
    agent = create_react_agent_graph()
    result = agent.invoke({
        "messages": [HumanMessage(content="What is 25 * 4?")],
        "tool_calls": [],
        "iterations": 0,
        "final_answer": ""
    })
    """)


if __name__ == "__main__":
    main()
