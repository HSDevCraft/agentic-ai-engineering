"""
Module 3.6: CrewAI Fundamentals
===============================

CrewAI is a framework for building multi-agent systems with role-based agents.
Think of it as assembling a team where each member has a specific role.
"""

import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    from crewai import Agent, Task, Crew, Process
    HAS_CREWAI = True
except ImportError:
    HAS_CREWAI = False
    print("Note: CrewAI not installed. Run: pip install crewai")
    Agent = Task = Crew = Process = None

try:
    from crewai_tools import SerperDevTool, WebsiteSearchTool
except ImportError:
    SerperDevTool = WebsiteSearchTool = None


# =============================================================================
# 1. Understanding CrewAI Core Concepts
# =============================================================================

"""
CrewAI has 4 main components:

1. AGENTS - The team members
   - Have a role (job title)
   - Have a goal (what they want to achieve)
   - Have a backstory (context about expertise)
   - Can use tools

2. TASKS - The work to be done
   - Have a description
   - Have expected output
   - Are assigned to agents
   - Can have dependencies

3. TOOLS - External capabilities
   - Search tools
   - File tools
   - Custom tools
   - API integrations

4. CREW - The team
   - Collection of agents
   - Collection of tasks
   - Process type (sequential/hierarchical)
   - Orchestration settings
"""


# =============================================================================
# 2. Creating Agents
# =============================================================================

def create_research_agents():
    """Create a team of research agents."""
    
    # Researcher Agent - Gathers information
    researcher = Agent(
        role="Senior Research Analyst",
        goal="Uncover cutting-edge developments and insights on given topics",
        backstory="""You are a seasoned research analyst with a keen eye for detail.
        You excel at finding relevant information, analyzing trends, and 
        synthesizing complex data into actionable insights. You are thorough
        and always verify information from multiple sources.""",
        verbose=True,
        allow_delegation=False,
        tools=[SerperDevTool()],  # Web search capability
        max_iter=5
    )
    
    # Writer Agent - Creates content
    writer = Agent(
        role="Technical Content Writer",
        goal="Create engaging and informative content based on research",
        backstory="""You are an experienced technical writer who transforms
        complex research into clear, engaging content. You have a talent for
        explaining difficult concepts in simple terms while maintaining
        technical accuracy. Your writing is always well-structured and
        compelling.""",
        verbose=True,
        allow_delegation=False,
        max_iter=5
    )
    
    # Editor Agent - Reviews and improves
    editor = Agent(
        role="Senior Content Editor",
        goal="Ensure content is polished, accurate, and publication-ready",
        backstory="""You are a meticulous editor with years of experience
        in technical publications. You have a sharp eye for errors, 
        inconsistencies, and areas that need improvement. You ensure all
        content meets the highest quality standards.""",
        verbose=True,
        allow_delegation=False,
        max_iter=3
    )
    
    return researcher, writer, editor


# =============================================================================
# 3. Creating Tasks
# =============================================================================

def create_research_tasks(researcher, writer, editor, topic: str):
    """Create tasks for the research crew."""
    
    # Task 1: Research
    research_task = Task(
        description=f"""Conduct comprehensive research on: {topic}
        
        Your research should cover:
        1. Current state and recent developments
        2. Key players and technologies
        3. Challenges and opportunities
        4. Future trends and predictions
        
        Provide detailed findings with sources where possible.""",
        expected_output="""A detailed research report with:
        - Executive summary
        - Key findings (at least 5 major points)
        - Supporting data and examples
        - Source references""",
        agent=researcher
    )
    
    # Task 2: Writing (depends on research)
    writing_task = Task(
        description=f"""Using the research provided, create a comprehensive article on: {topic}
        
        The article should:
        1. Have an engaging introduction
        2. Cover all key findings from research
        3. Include practical examples or use cases
        4. Provide actionable insights
        5. Have a compelling conclusion
        
        Target length: 1000-1500 words""",
        expected_output="""A well-structured article with:
        - Catchy headline
        - Introduction that hooks the reader
        - 4-6 main sections with subheadings
        - Conclusion with key takeaways
        - Professional tone throughout""",
        agent=writer,
        context=[research_task]  # This task depends on research
    )
    
    # Task 3: Editing (depends on writing)
    editing_task = Task(
        description="""Review and edit the article to ensure it is publication-ready.
        
        Focus on:
        1. Grammar and spelling
        2. Clarity and flow
        3. Technical accuracy
        4. Engagement and readability
        5. Consistency in tone and style
        
        Make necessary corrections and improvements.""",
        expected_output="""The final polished article with:
        - All errors corrected
        - Improved clarity where needed
        - Consistent formatting
        - A brief editor's note on changes made""",
        agent=editor,
        context=[writing_task]  # This task depends on writing
    )
    
    return [research_task, writing_task, editing_task]


# =============================================================================
# 4. Creating and Running a Crew
# =============================================================================

def create_research_crew(topic: str):
    """Create a complete research crew."""
    
    # Create agents
    researcher, writer, editor = create_research_agents()
    
    # Create tasks
    tasks = create_research_tasks(researcher, writer, editor, topic)
    
    # Create crew
    crew = Crew(
        agents=[researcher, writer, editor],
        tasks=tasks,
        process=Process.sequential,  # Tasks run in order
        verbose=True
    )
    
    return crew


def run_research_crew(topic: str) -> str:
    """Run the research crew on a topic."""
    crew = create_research_crew(topic)
    result = crew.kickoff()
    return result


# =============================================================================
# 5. Hierarchical Process
# =============================================================================

def create_hierarchical_crew(topic: str):
    """
    Create a crew with hierarchical process.
    
    In hierarchical mode:
    - A manager agent coordinates the team
    - Manager delegates tasks dynamically
    - More flexible than sequential
    """
    
    researcher, writer, editor = create_research_agents()
    
    # Manager agent (implicit in hierarchical process)
    manager = Agent(
        role="Project Manager",
        goal="Coordinate the team to produce high-quality research content",
        backstory="""You are an experienced project manager who excels at
        coordinating teams and ensuring deliverables meet quality standards.
        You delegate tasks effectively and provide clear guidance.""",
        verbose=True,
        allow_delegation=True
    )
    
    # Single comprehensive task
    main_task = Task(
        description=f"""Produce a comprehensive research article on: {topic}
        
        This involves:
        1. Researching the topic thoroughly
        2. Writing an engaging article
        3. Editing for quality
        
        Coordinate with the team to ensure high-quality output.""",
        expected_output="A polished, publication-ready article on the topic",
        agent=manager
    )
    
    crew = Crew(
        agents=[manager, researcher, writer, editor],
        tasks=[main_task],
        process=Process.hierarchical,
        verbose=True
    )
    
    return crew


# =============================================================================
# 6. Custom Configuration
# =============================================================================

def create_custom_crew_config():
    """Demonstrate various crew configuration options."""
    
    config = {
        # Memory settings
        "memory": True,  # Enable memory between tasks
        "memory_config": {
            "provider": "local",
            "config": {"path": "./crew_memory"}
        },
        
        # Execution settings
        "max_rpm": 10,  # Rate limiting
        "share_crew": False,
        
        # Output settings  
        "output_log_file": "crew_output.log",
        "full_output": True,
        
        # Planning
        "planning": True,  # Enable planning before execution
    }
    
    return config


# =============================================================================
# 7. Demonstration
# =============================================================================

def main():
    print("=" * 60)
    print("CREWAI FUNDAMENTALS")
    print("=" * 60)
    
    print("""
📌 CrewAI Core Concepts:

1. AGENTS - Team members with roles
   - role: Their job title/function
   - goal: What they aim to achieve
   - backstory: Their expertise context
   - tools: Capabilities they can use

2. TASKS - Work assignments
   - description: What needs to be done
   - expected_output: Desired result format
   - agent: Who does this task
   - context: Dependencies on other tasks

3. CREW - The assembled team
   - agents: List of team members
   - tasks: List of work items
   - process: sequential or hierarchical
    """)
    
    print("\n" + "-" * 60)
    print("Example: Research Article Crew")
    print("-" * 60)
    print("""
    Team Structure:
    ┌─────────────────────────────────────────┐
    │              RESEARCH CREW               │
    ├─────────────────────────────────────────┤
    │  👨‍🔬 Researcher → 📝 Writer → ✏️ Editor  │
    │                                          │
    │  Process: Sequential                     │
    │  Each agent completes before next starts │
    └─────────────────────────────────────────┘
    
    Task Flow:
    1. Researcher gathers information
    2. Writer creates article from research
    3. Editor polishes final content
    """)
    
    print("\n" + "-" * 60)
    print("Running the Crew (requires API keys)")
    print("-" * 60)
    print("""
    # To run:
    topic = "The Future of AI Agents in Software Development"
    result = run_research_crew(topic)
    print(result)
    """)
    
    print("\n[Uncomment and add API keys to run the crew]")


if __name__ == "__main__":
    main()
