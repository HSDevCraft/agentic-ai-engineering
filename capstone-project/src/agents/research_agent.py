"""
Capstone Project: Research Agent
================================

Specialist agent for gathering and synthesizing information from multiple sources.

Capabilities:
- Web search integration
- Academic paper search
- News aggregation
- Source credibility evaluation
- Information synthesis
"""

import os
import json
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

try:
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
    from langchain_core.prompts import ChatPromptTemplate
    HAS_LANGCHAIN = True
except ImportError:
    HAS_LANGCHAIN = False
    ChatOpenAI = HumanMessage = AIMessage = SystemMessage = ChatPromptTemplate = None

try:
    from pydantic import BaseModel, Field
except ImportError:
    BaseModel = object
    def Field(*a, **kw): return None

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# =============================================================================
# 1. Data Models
# =============================================================================

class SourceType(str, Enum):
    WEB = "web"
    ACADEMIC = "academic"
    NEWS = "news"
    INTERNAL = "internal"


class CredibilityScore(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    UNKNOWN = "unknown"


@dataclass
class SearchResult:
    """A single search result."""
    title: str
    url: str
    snippet: str
    source_type: SourceType
    credibility: CredibilityScore = CredibilityScore.UNKNOWN
    relevance_score: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass  
class ResearchFinding:
    """A synthesized finding from research."""
    claim: str
    evidence: List[str]
    sources: List[str]
    confidence: float
    category: str


class ResearchOutput(BaseModel):
    """Structured output from research agent."""
    query: str = Field(description="Original research query")
    summary: str = Field(description="Executive summary of findings")
    findings: List[Dict[str, Any]] = Field(description="Key findings with evidence")
    sources: List[Dict[str, str]] = Field(description="Sources used")
    confidence: float = Field(description="Overall confidence score", ge=0, le=1)
    limitations: List[str] = Field(description="Research limitations")


# =============================================================================
# 2. Search Tools
# =============================================================================

class SearchTools:
    """Collection of search tools for the research agent."""
    
    @staticmethod
    def search_web(query: str, limit: int = 10) -> List[SearchResult]:
        """
        Search the web for information.
        
        In production, integrate with:
        - Bing Search API
        - Google Custom Search
        - SerpAPI
        """
        # Mock implementation
        results = []
        for i in range(min(limit, 5)):
            results.append(SearchResult(
                title=f"Web Result {i+1}: {query}",
                url=f"https://example.com/article-{i}",
                snippet=f"Relevant information about {query}. This source discusses key aspects...",
                source_type=SourceType.WEB,
                credibility=CredibilityScore.MEDIUM,
                relevance_score=0.9 - (i * 0.1)
            ))
        return results
    
    @staticmethod
    def search_academic(query: str, limit: int = 5) -> List[SearchResult]:
        """
        Search academic papers.
        
        In production, integrate with:
        - Semantic Scholar API
        - arXiv API
        - PubMed
        """
        results = []
        for i in range(min(limit, 3)):
            results.append(SearchResult(
                title=f"Academic Paper: Research on {query}",
                url=f"https://arxiv.org/abs/2024.{1000+i}",
                snippet=f"Abstract: This paper presents a comprehensive study of {query}...",
                source_type=SourceType.ACADEMIC,
                credibility=CredibilityScore.HIGH,
                relevance_score=0.95 - (i * 0.05),
                metadata={"doi": f"10.1234/paper.{i}", "citations": 50 + i * 20}
            ))
        return results
    
    @staticmethod
    def search_news(query: str, limit: int = 5) -> List[SearchResult]:
        """
        Search recent news articles.
        
        In production, integrate with:
        - NewsAPI
        - Google News
        - Bing News
        """
        results = []
        for i in range(min(limit, 3)):
            results.append(SearchResult(
                title=f"News: Latest on {query}",
                url=f"https://news.example.com/{i}",
                snippet=f"Recent developments in {query} show significant progress...",
                source_type=SourceType.NEWS,
                credibility=CredibilityScore.MEDIUM,
                relevance_score=0.85 - (i * 0.1),
                metadata={"published": datetime.now().isoformat()}
            ))
        return results


# =============================================================================
# 3. Research Agent
# =============================================================================

class ResearchAgent:
    """
    Research specialist agent that gathers and synthesizes information.
    
    Workflow:
    1. Analyze query to determine search strategy
    2. Execute searches across multiple sources
    3. Evaluate source credibility
    4. Extract and synthesize findings
    5. Generate structured research output
    """
    
    SYSTEM_PROMPT = """You are an expert research analyst with skills in:
- Information gathering from diverse sources
- Critical evaluation of source credibility
- Synthesizing complex information
- Identifying key findings and patterns

Your research should be:
- Thorough and comprehensive
- Well-sourced with citations
- Balanced and objective
- Clear about confidence levels and limitations

When analyzing information:
1. Cross-reference facts across multiple sources
2. Note any contradictions or uncertainties
3. Prioritize high-credibility sources
4. Distinguish facts from opinions"""

    def __init__(self, model: str = "gpt-4-turbo-preview"):
        self.llm = ChatOpenAI(model=model, temperature=0.3)
        self.search_tools = SearchTools()
    
    def run(self, query: str, depth: str = "standard") -> ResearchOutput:
        """
        Execute research on a query.
        
        Args:
            query: Research question or topic
            depth: "quick", "standard", or "comprehensive"
            
        Returns:
            Structured research output
        """
        # Step 1: Analyze query and plan search strategy
        search_plan = self._plan_search(query, depth)
        
        # Step 2: Execute searches
        all_results = self._execute_searches(query, search_plan)
        
        # Step 3: Evaluate and filter results
        evaluated_results = self._evaluate_results(all_results, query)
        
        # Step 4: Extract findings
        findings = self._extract_findings(query, evaluated_results)
        
        # Step 5: Synthesize and generate output
        output = self._synthesize_output(query, findings, evaluated_results)
        
        return output
    
    def _plan_search(self, query: str, depth: str) -> Dict[str, int]:
        """Plan search strategy based on query and depth."""
        limits = {
            "quick": {"web": 3, "academic": 1, "news": 2},
            "standard": {"web": 5, "academic": 3, "news": 3},
            "comprehensive": {"web": 10, "academic": 5, "news": 5}
        }
        return limits.get(depth, limits["standard"])
    
    def _execute_searches(self, query: str, plan: Dict[str, int]) -> List[SearchResult]:
        """Execute planned searches."""
        results = []
        
        if plan.get("web", 0) > 0:
            results.extend(self.search_tools.search_web(query, plan["web"]))
        
        if plan.get("academic", 0) > 0:
            results.extend(self.search_tools.search_academic(query, plan["academic"]))
        
        if plan.get("news", 0) > 0:
            results.extend(self.search_tools.search_news(query, plan["news"]))
        
        return results
    
    def _evaluate_results(
        self, 
        results: List[SearchResult], 
        query: str
    ) -> List[SearchResult]:
        """Evaluate and rank results by relevance and credibility."""
        # Sort by combination of relevance and credibility
        credibility_weights = {
            CredibilityScore.HIGH: 1.0,
            CredibilityScore.MEDIUM: 0.7,
            CredibilityScore.LOW: 0.4,
            CredibilityScore.UNKNOWN: 0.5
        }
        
        for result in results:
            cred_weight = credibility_weights[result.credibility]
            result.relevance_score = result.relevance_score * cred_weight
        
        # Sort by adjusted relevance
        results.sort(key=lambda r: r.relevance_score, reverse=True)
        
        return results
    
    def _extract_findings(
        self, 
        query: str, 
        results: List[SearchResult]
    ) -> List[ResearchFinding]:
        """Extract key findings from search results."""
        # Use LLM to extract and categorize findings
        results_text = "\n\n".join([
            f"Source: {r.title}\nURL: {r.url}\nContent: {r.snippet}"
            for r in results[:10]  # Top 10 results
        ])
        
        prompt = f"""Analyze these search results and extract key findings related to: {query}

Search Results:
{results_text}

Extract 3-5 key findings. For each finding:
1. State the claim clearly
2. List supporting evidence
3. Rate confidence (0-1)
4. Categorize the finding

Respond in JSON format:
{{
    "findings": [
        {{
            "claim": "The main finding",
            "evidence": ["evidence 1", "evidence 2"],
            "sources": ["source title 1"],
            "confidence": 0.8,
            "category": "category name"
        }}
    ]
}}"""
        
        response = self.llm.invoke([HumanMessage(content=prompt)])
        
        try:
            data = json.loads(response.content)
            findings = []
            for f in data.get("findings", []):
                findings.append(ResearchFinding(
                    claim=f.get("claim", ""),
                    evidence=f.get("evidence", []),
                    sources=f.get("sources", []),
                    confidence=f.get("confidence", 0.5),
                    category=f.get("category", "general")
                ))
            return findings
        except json.JSONDecodeError:
            return []
    
    def _synthesize_output(
        self,
        query: str,
        findings: List[ResearchFinding],
        results: List[SearchResult]
    ) -> ResearchOutput:
        """Synthesize findings into final research output."""
        # Generate summary
        findings_text = "\n".join([
            f"- {f.claim} (confidence: {f.confidence:.0%})"
            for f in findings
        ])
        
        summary_prompt = f"""Based on these research findings about "{query}":

{findings_text}

Write a concise executive summary (2-3 paragraphs) that:
1. Directly addresses the research question
2. Highlights the most important findings
3. Notes any areas of uncertainty"""
        
        summary_response = self.llm.invoke([HumanMessage(content=summary_prompt)])
        
        # Calculate overall confidence
        if findings:
            overall_confidence = sum(f.confidence for f in findings) / len(findings)
        else:
            overall_confidence = 0.0
        
        # Identify limitations
        limitations = self._identify_limitations(results, findings)
        
        return ResearchOutput(
            query=query,
            summary=summary_response.content,
            findings=[
                {
                    "claim": f.claim,
                    "evidence": f.evidence,
                    "sources": f.sources,
                    "confidence": f.confidence,
                    "category": f.category
                }
                for f in findings
            ],
            sources=[
                {"title": r.title, "url": r.url, "type": r.source_type.value}
                for r in results[:10]
            ],
            confidence=overall_confidence,
            limitations=limitations
        )
    
    def _identify_limitations(
        self,
        results: List[SearchResult],
        findings: List[ResearchFinding]
    ) -> List[str]:
        """Identify research limitations."""
        limitations = []
        
        # Check source diversity
        source_types = set(r.source_type for r in results)
        if len(source_types) < 2:
            limitations.append("Limited source diversity")
        
        # Check academic sources
        academic_count = sum(1 for r in results if r.source_type == SourceType.ACADEMIC)
        if academic_count == 0:
            limitations.append("No peer-reviewed academic sources")
        
        # Check confidence levels
        low_confidence = sum(1 for f in findings if f.confidence < 0.5)
        if low_confidence > len(findings) / 2:
            limitations.append("Many findings have low confidence")
        
        # Check for recency
        limitations.append("Results may not reflect the most recent developments")
        
        return limitations


# =============================================================================
# 4. Demo
# =============================================================================

def main():
    print("=" * 60)
    print("CAPSTONE: RESEARCH AGENT")
    print("=" * 60)
    
    print("""
📌 Research Agent Capabilities:

1. MULTI-SOURCE SEARCH
   - Web search for general information
   - Academic paper search
   - News aggregation

2. SOURCE EVALUATION
   - Credibility scoring
   - Relevance ranking
   - Cross-referencing

3. FINDING EXTRACTION
   - Key claim identification
   - Evidence gathering
   - Confidence scoring

4. SYNTHESIS
   - Executive summary generation
   - Structured output
   - Limitation identification

Usage:
    agent = ResearchAgent()
    result = agent.run(
        query="What are the latest advances in AI agents?",
        depth="comprehensive"
    )
    
    print(result.summary)
    for finding in result.findings:
        print(f"- {finding['claim']}")
    """)


if __name__ == "__main__":
    main()
