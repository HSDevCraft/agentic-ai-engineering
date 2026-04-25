"""
Module 4.1: Autonomous Research Agent
=====================================

A fully autonomous research agent that can:
- Search multiple sources (web, academic, news)
- Evaluate source credibility
- Cross-reference facts
- Generate comprehensive reports with citations
"""

import os
import json
import hashlib
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

try:
    from openai import OpenAI
    from dotenv import load_dotenv
    load_dotenv()
    _client = OpenAI(api_key=os.getenv("OPENAI_API_KEY")) if os.getenv("OPENAI_API_KEY") else None
except ImportError:
    _client = None

client = _client  # backward compat


# =============================================================================
# 1. Data Structures
# =============================================================================

class SourceType(Enum):
    WEB = "web"
    ACADEMIC = "academic"
    NEWS = "news"
    INTERNAL = "internal"
    EXPERT = "expert"


class CredibilityLevel(Enum):
    HIGH = "high"           # Peer-reviewed, official sources
    MEDIUM = "medium"       # Reputable news, known blogs
    LOW = "low"             # Unknown sources, user content
    UNVERIFIED = "unverified"


@dataclass
class Source:
    """Represents a research source."""
    id: str
    url: str
    title: str
    content: str
    source_type: SourceType
    credibility: CredibilityLevel
    retrieved_at: datetime
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @classmethod
    def create(cls, url: str, title: str, content: str, source_type: SourceType) -> 'Source':
        return cls(
            id=hashlib.md5(url.encode()).hexdigest()[:12],
            url=url,
            title=title,
            content=content,
            source_type=source_type,
            credibility=CredibilityLevel.UNVERIFIED,
            retrieved_at=datetime.now()
        )


@dataclass
class Fact:
    """A fact extracted from research."""
    claim: str
    sources: List[str]  # Source IDs
    confidence: float   # 0-1
    verified: bool
    contradictions: List[str] = field(default_factory=list)


@dataclass
class ResearchReport:
    """Final research report."""
    query: str
    summary: str
    key_findings: List[Fact]
    sources: List[Source]
    methodology: str
    limitations: List[str]
    created_at: datetime = field(default_factory=datetime.now)
    
    def to_markdown(self) -> str:
        """Convert report to markdown format."""
        md = f"""# Research Report: {self.query}

**Generated:** {self.created_at.strftime('%Y-%m-%d %H:%M')}

## Executive Summary
{self.summary}

## Key Findings
"""
        for i, fact in enumerate(self.key_findings, 1):
            confidence_emoji = "🟢" if fact.confidence > 0.8 else "🟡" if fact.confidence > 0.5 else "🔴"
            md += f"\n{i}. {confidence_emoji} {fact.claim}\n"
            md += f"   - Confidence: {fact.confidence:.0%}\n"
            md += f"   - Sources: {', '.join(fact.sources)}\n"
        
        md += "\n## Sources\n"
        for source in self.sources:
            md += f"- [{source.title}]({source.url}) ({source.credibility.value})\n"
        
        md += f"\n## Methodology\n{self.methodology}\n"
        
        md += "\n## Limitations\n"
        for limitation in self.limitations:
            md += f"- {limitation}\n"
        
        return md


# =============================================================================
# 2. Search Tools
# =============================================================================

class SearchEngine:
    """Multi-source search engine."""
    
    def search_web(self, query: str, limit: int = 10) -> List[Source]:
        """Search the web for information."""
        # In production, use actual search APIs (Bing, Google, etc.)
        # Mock implementation for demonstration
        results = []
        for i in range(min(limit, 5)):
            results.append(Source.create(
                url=f"https://example.com/article-{i}",
                title=f"Web Result {i+1}: {query}",
                content=f"Content about {query} from web source {i+1}...",
                source_type=SourceType.WEB
            ))
        return results
    
    def search_academic(self, query: str, limit: int = 5) -> List[Source]:
        """Search academic papers (Semantic Scholar, arXiv, etc.)."""
        results = []
        for i in range(min(limit, 3)):
            source = Source.create(
                url=f"https://arxiv.org/abs/2024.{i}",
                title=f"Academic Paper: {query} - Study {i+1}",
                content=f"Abstract: This paper investigates {query}...",
                source_type=SourceType.ACADEMIC
            )
            source.credibility = CredibilityLevel.HIGH
            source.metadata = {"doi": f"10.1234/example.{i}", "citations": 42 + i * 10}
            results.append(source)
        return results
    
    def search_news(self, query: str, limit: int = 5) -> List[Source]:
        """Search news sources."""
        results = []
        for i in range(min(limit, 3)):
            source = Source.create(
                url=f"https://news.example.com/{i}",
                title=f"News: {query} - Latest Updates",
                content=f"Breaking news about {query}...",
                source_type=SourceType.NEWS
            )
            source.credibility = CredibilityLevel.MEDIUM
            results.append(source)
        return results


# =============================================================================
# 3. Source Evaluator
# =============================================================================

class SourceEvaluator:
    """Evaluates credibility and relevance of sources."""
    
    def __init__(self, model: str = "gpt-4-turbo-preview"):
        self.model = model
        self.trusted_domains = {
            "arxiv.org", "nature.com", "science.org", "ieee.org",
            "gov", "edu", "who.int", "cdc.gov"
        }
        self.suspicious_patterns = [
            "fake", "hoax", "conspiracy", "unverified"
        ]
    
    def evaluate(self, source: Source) -> Tuple[CredibilityLevel, float]:
        """Evaluate a source's credibility."""
        score = 0.5  # Start at neutral
        
        # Check domain
        domain = source.url.split('/')[2] if '/' in source.url else source.url
        if any(trusted in domain for trusted in self.trusted_domains):
            score += 0.3
        
        # Check source type
        if source.source_type == SourceType.ACADEMIC:
            score += 0.2
        elif source.source_type == SourceType.NEWS:
            score += 0.1
        
        # Check for citations/references
        if source.metadata.get("citations", 0) > 50:
            score += 0.1
        
        # Check for suspicious patterns
        content_lower = source.content.lower()
        if any(pattern in content_lower for pattern in self.suspicious_patterns):
            score -= 0.3
        
        # Normalize score
        score = max(0, min(1, score))
        
        # Determine credibility level
        if score >= 0.8:
            credibility = CredibilityLevel.HIGH
        elif score >= 0.5:
            credibility = CredibilityLevel.MEDIUM
        elif score >= 0.3:
            credibility = CredibilityLevel.LOW
        else:
            credibility = CredibilityLevel.UNVERIFIED
        
        return credibility, score
    
    def cross_reference(self, fact: str, sources: List[Source]) -> Tuple[bool, float, List[str]]:
        """Cross-reference a fact across multiple sources."""
        supporting = []
        contradicting = []
        
        prompt = f"""Analyze if this fact is supported or contradicted by the following sources.

Fact: {fact}

Sources:
"""
        for i, source in enumerate(sources):
            prompt += f"\n{i+1}. {source.title}: {source.content[:500]}"
        
        prompt += """

Respond in JSON format:
{
    "supporting_sources": [list of source numbers that support],
    "contradicting_sources": [list of source numbers that contradict],
    "confidence": 0.0-1.0
}"""
        
        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"}
        )
        
        result = json.loads(response.choices[0].message.content)
        
        supporting_ids = [sources[i-1].id for i in result.get("supporting_sources", []) if i <= len(sources)]
        contradicting_ids = [sources[i-1].id for i in result.get("contradicting_sources", []) if i <= len(sources)]
        confidence = result.get("confidence", 0.5)
        
        verified = len(supporting_ids) >= 2 and len(contradicting_ids) == 0
        
        return verified, confidence, contradicting_ids


# =============================================================================
# 4. Fact Extractor
# =============================================================================

class FactExtractor:
    """Extracts and validates facts from sources."""
    
    def __init__(self, model: str = "gpt-4-turbo-preview"):
        self.model = model
    
    def extract_facts(self, query: str, sources: List[Source]) -> List[Fact]:
        """Extract key facts from sources."""
        prompt = f"""Extract key facts relevant to the research query from these sources.

Research Query: {query}

Sources:
"""
        for i, source in enumerate(sources):
            prompt += f"\n[{source.id}] {source.title}:\n{source.content[:1000]}\n"
        
        prompt += """

Extract 5-10 key facts. For each fact, list which source IDs support it.
Respond in JSON format:
{
    "facts": [
        {
            "claim": "The fact statement",
            "source_ids": ["id1", "id2"],
            "confidence": 0.0-1.0
        }
    ]
}"""
        
        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"}
        )
        
        result = json.loads(response.choices[0].message.content)
        
        facts = []
        for fact_data in result.get("facts", []):
            facts.append(Fact(
                claim=fact_data.get("claim", ""),
                sources=fact_data.get("source_ids", []),
                confidence=fact_data.get("confidence", 0.5),
                verified=False
            ))
        
        return facts


# =============================================================================
# 5. Report Generator
# =============================================================================

class ReportGenerator:
    """Generates comprehensive research reports."""
    
    def __init__(self, model: str = "gpt-4-turbo-preview"):
        self.model = model
    
    def generate(
        self,
        query: str,
        facts: List[Fact],
        sources: List[Source]
    ) -> ResearchReport:
        """Generate a research report."""
        
        # Generate summary
        summary = self._generate_summary(query, facts)
        
        # Identify limitations
        limitations = self._identify_limitations(sources, facts)
        
        # Document methodology
        methodology = self._document_methodology(sources)
        
        return ResearchReport(
            query=query,
            summary=summary,
            key_findings=facts,
            sources=sources,
            methodology=methodology,
            limitations=limitations
        )
    
    def _generate_summary(self, query: str, facts: List[Fact]) -> str:
        """Generate executive summary."""
        facts_text = "\n".join([f"- {f.claim} (confidence: {f.confidence:.0%})" for f in facts])
        
        prompt = f"""Write a concise executive summary (2-3 paragraphs) for a research report.

Research Query: {query}

Key Facts:
{facts_text}

The summary should:
1. Directly answer the research question
2. Highlight the most important findings
3. Note confidence levels where relevant
4. Be written in a professional, objective tone"""
        
        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}]
        )
        
        return response.choices[0].message.content
    
    def _identify_limitations(self, sources: List[Source], facts: List[Fact]) -> List[str]:
        """Identify research limitations."""
        limitations = []
        
        # Check source diversity
        source_types = set(s.source_type for s in sources)
        if len(source_types) < 2:
            limitations.append("Limited source diversity - findings based primarily on one type of source")
        
        # Check credibility
        low_cred = sum(1 for s in sources if s.credibility in [CredibilityLevel.LOW, CredibilityLevel.UNVERIFIED])
        if low_cred > len(sources) / 2:
            limitations.append("Many sources have low or unverified credibility")
        
        # Check fact verification
        unverified = sum(1 for f in facts if not f.verified)
        if unverified > len(facts) / 2:
            limitations.append("Several facts could not be cross-referenced across multiple sources")
        
        # Check contradictions
        contradicted = sum(1 for f in facts if f.contradictions)
        if contradicted > 0:
            limitations.append(f"{contradicted} findings have contradicting information in sources")
        
        return limitations
    
    def _document_methodology(self, sources: List[Source]) -> str:
        """Document research methodology."""
        source_counts = {}
        for s in sources:
            source_counts[s.source_type.value] = source_counts.get(s.source_type.value, 0) + 1
        
        methodology = f"""This research was conducted using an automated multi-source approach:

1. **Source Collection**: Gathered {len(sources)} sources across {len(source_counts)} categories:
"""
        for stype, count in source_counts.items():
            methodology += f"   - {stype}: {count} sources\n"
        
        methodology += """
2. **Credibility Assessment**: Each source was evaluated for credibility based on:
   - Domain reputation
   - Source type
   - Citation count (for academic sources)
   - Content analysis

3. **Fact Extraction**: Key facts were extracted using NLP and cross-referenced across sources.

4. **Verification**: Facts were verified by checking consistency across multiple independent sources.
"""
        return methodology


# =============================================================================
# 6. Autonomous Research Agent
# =============================================================================

class AutonomousResearchAgent:
    """
    Fully autonomous research agent that conducts comprehensive research.
    
    Capabilities:
    - Multi-source search (web, academic, news)
    - Source credibility evaluation
    - Fact extraction and verification
    - Cross-referencing across sources
    - Comprehensive report generation
    """
    
    def __init__(self, model: str = "gpt-4-turbo-preview"):
        self.model = model
        self.search_engine = SearchEngine()
        self.evaluator = SourceEvaluator(model)
        self.extractor = FactExtractor(model)
        self.generator = ReportGenerator(model)
    
    def research(
        self,
        query: str,
        depth: str = "standard",  # "quick", "standard", "comprehensive"
        source_types: List[SourceType] = None
    ) -> ResearchReport:
        """Conduct autonomous research on a topic."""
        
        print(f"\n🔍 Starting research: {query}")
        print(f"   Depth: {depth}")
        
        # Determine search parameters
        limits = {"quick": 3, "standard": 5, "comprehensive": 10}
        limit = limits.get(depth, 5)
        
        if source_types is None:
            source_types = [SourceType.WEB, SourceType.ACADEMIC, SourceType.NEWS]
        
        # Step 1: Gather sources
        print("\n📚 Step 1: Gathering sources...")
        sources = self._gather_sources(query, source_types, limit)
        print(f"   Found {len(sources)} sources")
        
        # Step 2: Evaluate credibility
        print("\n🔎 Step 2: Evaluating source credibility...")
        sources = self._evaluate_sources(sources)
        cred_counts = {}
        for s in sources:
            cred_counts[s.credibility.value] = cred_counts.get(s.credibility.value, 0) + 1
        print(f"   Credibility breakdown: {cred_counts}")
        
        # Step 3: Extract facts
        print("\n📝 Step 3: Extracting facts...")
        facts = self.extractor.extract_facts(query, sources)
        print(f"   Extracted {len(facts)} facts")
        
        # Step 4: Verify facts
        print("\n✅ Step 4: Cross-referencing facts...")
        facts = self._verify_facts(facts, sources)
        verified = sum(1 for f in facts if f.verified)
        print(f"   Verified {verified}/{len(facts)} facts")
        
        # Step 5: Generate report
        print("\n📄 Step 5: Generating report...")
        report = self.generator.generate(query, facts, sources)
        
        print("\n✨ Research complete!")
        return report
    
    def _gather_sources(
        self,
        query: str,
        source_types: List[SourceType],
        limit: int
    ) -> List[Source]:
        """Gather sources from multiple search engines."""
        all_sources = []
        
        for stype in source_types:
            if stype == SourceType.WEB:
                all_sources.extend(self.search_engine.search_web(query, limit))
            elif stype == SourceType.ACADEMIC:
                all_sources.extend(self.search_engine.search_academic(query, limit))
            elif stype == SourceType.NEWS:
                all_sources.extend(self.search_engine.search_news(query, limit))
        
        return all_sources
    
    def _evaluate_sources(self, sources: List[Source]) -> List[Source]:
        """Evaluate credibility of all sources."""
        for source in sources:
            credibility, score = self.evaluator.evaluate(source)
            source.credibility = credibility
            source.metadata["credibility_score"] = score
        
        # Sort by credibility
        cred_order = {
            CredibilityLevel.HIGH: 0,
            CredibilityLevel.MEDIUM: 1,
            CredibilityLevel.LOW: 2,
            CredibilityLevel.UNVERIFIED: 3
        }
        sources.sort(key=lambda s: cred_order[s.credibility])
        
        return sources
    
    def _verify_facts(self, facts: List[Fact], sources: List[Source]) -> List[Fact]:
        """Verify facts by cross-referencing."""
        for fact in facts:
            # Get sources that mentioned this fact
            relevant_sources = [s for s in sources if s.id in fact.sources]
            
            if len(relevant_sources) >= 2:
                verified, confidence, contradictions = self.evaluator.cross_reference(
                    fact.claim,
                    sources
                )
                fact.verified = verified
                fact.confidence = confidence
                fact.contradictions = contradictions
            else:
                fact.verified = False
                fact.confidence = min(fact.confidence, 0.5)
        
        # Sort by confidence
        facts.sort(key=lambda f: f.confidence, reverse=True)
        
        return facts


# =============================================================================
# 7. Demo
# =============================================================================

def main():
    print("=" * 60)
    print("AUTONOMOUS RESEARCH AGENT")
    print("=" * 60)
    
    agent = AutonomousResearchAgent()
    
    # Demo research
    print("""
📌 Research Agent Capabilities:

1. MULTI-SOURCE SEARCH
   - Web search (general information)
   - Academic search (peer-reviewed papers)
   - News search (current events)
   
2. CREDIBILITY EVALUATION
   - Domain reputation scoring
   - Source type weighting
   - Suspicious pattern detection
   
3. FACT EXTRACTION
   - Key claims identification
   - Source attribution
   - Confidence scoring
   
4. CROSS-REFERENCING
   - Multi-source verification
   - Contradiction detection
   - Confidence adjustment
   
5. REPORT GENERATION
   - Executive summary
   - Findings with citations
   - Methodology documentation
   - Limitations identification
""")
    
    print("\n" + "-" * 60)
    print("EXAMPLE RESEARCH FLOW")
    print("-" * 60)
    
    # Show workflow
    print("""
    # Initialize agent
    agent = AutonomousResearchAgent()
    
    # Conduct research
    report = agent.research(
        query="What are the latest advances in AI agents?",
        depth="comprehensive",
        source_types=[SourceType.ACADEMIC, SourceType.NEWS]
    )
    
    # Get markdown report
    print(report.to_markdown())
    
    # Access structured data
    for fact in report.key_findings:
        print(f"Fact: {fact.claim}")
        print(f"Confidence: {fact.confidence:.0%}")
        print(f"Verified: {fact.verified}")
    """)
    
    print("\n" + "=" * 60)
    print("RESEARCH DEPTH LEVELS")
    print("=" * 60)
    print("""
    QUICK (3 sources per type)
    - Fast results
    - Basic verification
    - Good for simple queries
    
    STANDARD (5 sources per type)  
    - Balanced depth
    - Cross-referencing
    - Most common use case
    
    COMPREHENSIVE (10 sources per type)
    - Maximum coverage
    - Thorough verification
    - Academic/professional research
    """)


if __name__ == "__main__":
    main()
